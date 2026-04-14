"""
Main entry point for the Threat Intelligence NLP system.

Usage:
    # Train models on the local NVD JSON files in data/raw/
    python main.py --mode train --model lstm
    python main.py --mode train --model cnn
    python main.py --mode train --model bert

    # Evaluate or serve
    python main.py --mode eval  --model bert
    python main.py --mode serve --model bert

Drop NVD 2.0 JSON feed files named `nvdcve-2.0-<year>.json` into
`data/raw/`; years are discovered automatically.
"""

import argparse
import logging
import platform
import sys
import os
import time
from datetime import datetime

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from config import Config
from data.loader import NVDJSONLoader
from data.preprocessor import TextPreprocessor
from data.dataset import create_data_loaders
from models.multitask import MultiTaskModel
from training.trainer import Trainer
from training.evaluate import Evaluator
from utils.helpers import set_seed, get_device, setup_logging

logger = logging.getLogger(__name__)


def _log_environment(args, config: Config, device: torch.device) -> None:
    """Log hardware / software / hyperparameter metadata at the start of a run."""
    logger.info("=" * 72)
    logger.info(f"  Run: train  |  model={args.model}  |  started={datetime.now().isoformat(timespec='seconds')}")
    logger.info("=" * 72)
    logger.info(f"Python     : {platform.python_version()}")
    logger.info(f"Platform   : {platform.platform()}")
    logger.info(f"Processor  : {platform.processor()}")
    logger.info(f"PyTorch    : {torch.__version__}")
    logger.info(f"Device     : {device}")
    if device.type == "cuda":
        logger.info(f"GPU        : {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA       : {torch.version.cuda}")
    logger.info(f"Seed       : {config.training.seed}")
    logger.info(
        f"Hyperparams: epochs={config.training.epochs}  "
        f"batch={config.training.batch_size}  "
        f"lr={config.training.learning_rate}  "
        f"weight_decay={config.training.weight_decay}  "
        f"patience={config.training.patience}"
    )
    if args.model == "bert":
        logger.info(
            f"BERT       : model={config.bert.model_name}  "
            f"batch={config.training.bert_batch_size}  lr={config.bert.learning_rate}"
        )
    logger.info(
        f"Years      : start={args.start_year}  end={args.end_year}"
    )
    logger.info("-" * 72)


def train(config: Config, args):
    """Train a multi-task vulnerability classifier."""
    device = get_device(config.training.device)
    set_seed(config.training.seed)

    _log_environment(args, config, device)
    run_start = time.time()

    # --- Data ---
    loader = NVDJSONLoader(config)
    df = loader.load(start_year=args.start_year, end_year=args.end_year)
    loader.get_dataset_stats(df)

    preprocessor = TextPreprocessor(config)
    df = preprocessor.process_dataframe(df)
    preprocessor.build_vocabulary(df["cleaned_text"].tolist())
    preprocessor.save()

    # BERT tokenizer
    tokenizer = None
    if args.model == "bert":
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(config.bert.model_name)

    train_loader, val_loader, test_loader = create_data_loaders(
        df, preprocessor, config,
        model_type=args.model,
        tokenizer=tokenizer,
    )

    # --- Class weights ---
    class_weights = None
    if config.training.use_class_weights:
        class_weights = {}
        for col, name, n_cls in [
            ("vuln_type_id", "vuln_type", config.task.num_vuln_types),
            ("severity_id", "severity", config.task.num_severity),
            ("cwe_id", "cwe", config.task.num_cwe),
        ]:
            w = preprocessor.compute_class_weights(df[col].values, n_cls)
            class_weights[name] = torch.tensor(w, dtype=torch.float32)

    # --- Model ---
    model = MultiTaskModel(
        config,
        encoder_type=args.model,
        vocab_size=preprocessor.vocab_size,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {args.model}  |  Total params: {total_params:,}  |  Trainable: {trainable:,}")

    # --- Train ---
    ckpt_name = f"best_{args.model}.pt"
    trainer = Trainer(model, config, device, class_weights, checkpoint_name=ckpt_name)
    train_start = time.time()
    trainer.fit(train_loader, val_loader)
    train_elapsed = time.time() - train_start

    # --- Test evaluation ---
    logger.info("Running final evaluation on test set...")
    trainer.load_checkpoint(ckpt_name)

    evaluator = Evaluator(config)

    # Collect test predictions for full report
    model.eval()
    all_preds = {"vuln_type": [], "severity": [], "cwe": []}
    all_targets = {"vuln_type": [], "severity": [], "cwe": []}

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            targets = {
                "vuln_type": batch["vuln_type"],
                "severity": batch["severity"],
                "cwe": batch["cwe"],
            }
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            logits = model(input_ids, attention_mask)
            for task_name in all_preds:
                preds = logits[task_name].argmax(dim=1).cpu().numpy()
                all_preds[task_name].extend(preds)
                all_targets[task_name].extend(targets[task_name].numpy())

    test_metrics = evaluator.compute_metrics(all_targets, all_preds)
    report = evaluator.full_report(all_targets, all_preds)
    per_class = evaluator.compute_per_class_f1(all_targets, all_preds)

    total_elapsed = time.time() - run_start

    def _fmt_hms(s: float) -> str:
        h, rem = divmod(int(s), 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    logger.info("=" * 72)
    logger.info("  FINAL TEST METRICS")
    logger.info("=" * 72)
    for task_name in ("vuln_type", "severity", "cwe"):
        m = test_metrics[task_name]
        logger.info(
            f"{task_name:10s}  acc={m['accuracy']:.4f}  "
            f"macro_f1={m['macro_f1']:.4f}  micro_f1={m['micro_f1']:.4f}  "
            f"macro_p={m['macro_precision']:.4f}  macro_r={m['macro_recall']:.4f}"
        )
    avg_macro_f1 = float(np.mean([test_metrics[t]["macro_f1"] for t in ("vuln_type", "severity", "cwe")]))
    avg_acc = float(np.mean([test_metrics[t]["accuracy"] for t in ("vuln_type", "severity", "cwe")]))
    logger.info(f"{'average':10s}  acc={avg_acc:.4f}  macro_f1={avg_macro_f1:.4f}")
    logger.info("-" * 72)
    logger.info(f"Best validation avg_f1 : {trainer.best_val_f1:.4f}")
    logger.info(f"Training wall-clock    : {_fmt_hms(train_elapsed)} ({train_elapsed:.1f}s)")
    logger.info(f"Total run wall-clock   : {_fmt_hms(total_elapsed)} ({total_elapsed:.1f}s)")
    logger.info("=" * 72)
    logger.info(f"Full classification report:\n{report}")

    logger.info("Per-class F1 scores:")
    for task, scores in per_class.items():
        logger.info(f"  [{task}]")
        for cls_name, f1 in scores.items():
            logger.info(f"    {cls_name:30s}  {f1:.4f}")

    logger.info("Training complete.")


def evaluate(config: Config, args):
    """Evaluate a saved model on the test set."""
    device = get_device(config.training.device)
    set_seed(config.training.seed)

    preprocessor = TextPreprocessor(config)
    preprocessor.load()

    loader = NVDJSONLoader(config)
    df = loader.load(start_year=args.start_year, end_year=args.end_year)
    df = preprocessor.process_dataframe(df)

    tokenizer = None
    if args.model == "bert":
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(config.bert.model_name)

    _, _, test_loader = create_data_loaders(
        df, preprocessor, config,
        model_type=args.model,
        tokenizer=tokenizer,
    )

    model = MultiTaskModel(config, args.model, preprocessor.vocab_size)
    ckpt_path = os.path.join(config.training.checkpoint_dir, f"best_{args.model}.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(config.training.checkpoint_dir, "best_model.pt")
    # weights_only=False: checkpoint embeds the Config dataclass which
    # PyTorch 2.6's safe loader rejects. File is produced by our own trainer.
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    evaluator = Evaluator(config)
    all_preds = {"vuln_type": [], "severity": [], "cwe": []}
    all_targets = {"vuln_type": [], "severity": [], "cwe": []}

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            targets = {
                "vuln_type": batch["vuln_type"],
                "severity": batch["severity"],
                "cwe": batch["cwe"],
            }
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            logits = model(input_ids, attention_mask)
            for task_name in all_preds:
                preds = logits[task_name].argmax(dim=1).cpu().numpy()
                all_preds[task_name].extend(preds)
                all_targets[task_name].extend(targets[task_name].numpy())

    report = evaluator.full_report(all_targets, all_preds)
    print(report)

    per_class = evaluator.compute_per_class_f1(all_targets, all_preds)
    for task, scores in per_class.items():
        print(f"\n{task} per-class F1:")
        for cls_name, f1 in scores.items():
            print(f"  {cls_name:30s}  {f1:.4f}")


def serve(config: Config, args):
    """Launch the FastAPI inference server.

    A trained checkpoint is optional — the API always runs retrieval-based
    analysis over the local NVD data. If a checkpoint is available, it is
    loaded on startup and its predictions are added to each response.
    """
    import uvicorn

    ckpt_dir = config.training.checkpoint_dir
    ckpt_path = os.path.join(ckpt_dir, f"best_{args.model}.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    if os.path.exists(ckpt_path):
        os.environ["MODEL_CHECKPOINT"] = ckpt_path
        logger.info(f"Checkpoint found at {ckpt_path} — will be loaded on startup.")
    else:
        logger.warning(
            f"No checkpoint at {ckpt_path} — serving in retrieval-only mode."
        )

    # Import after setting env so the lifespan picks it up.
    from api.app import app

    uvicorn.run(app, host=config.api.host, port=config.api.port)


def main():
    parser = argparse.ArgumentParser(
        description="Applied Deep Learning for Threat Intelligence using NLP"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "eval", "serve"],
        default="serve",
        help="Operation mode (default: serve).",
    )
    parser.add_argument(
        "--model",
        choices=["lstm", "cnn", "bert"],
        default="lstm",
        help="Model architecture (default: lstm).",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=None,
        help="Inclusive lower bound on year of NVD JSON files to load (default: all discovered).",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=None,
        help="Inclusive upper bound on year of NVD JSON files to load (default: all discovered).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")

    args = parser.parse_args()

    config = Config()

    log_file = None
    if args.mode in ("train", "eval"):
        log_dir = config.training.log_dir
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file = os.path.join(log_dir, f"{args.mode}_{args.model}_{stamp}.txt")

    setup_logging(log_file=log_file)
    if log_file:
        logger.info(f"Logging to {log_file}")

    # Apply CLI overrides
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr

    if args.mode == "train":
        train(config, args)
    elif args.mode == "eval":
        evaluate(config, args)
    elif args.mode == "serve":
        serve(config, args)


if __name__ == "__main__":
    main()
