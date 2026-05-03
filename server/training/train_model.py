import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import sys
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import Config
from data.loader import CVELoader
from data.preprocessor import TextPreprocessor
from data.labels import LabelManager
from models.cnn import CNNEncoder
from models.lstm import LSTMEncoder
from models.gru import GRUEncoder
from models.rcnn import RCNNEncoder
from models.textgcn import TextGCNEncoder
from models.multitask import MultiTaskModel
from training.trainer import Trainer

def prepare_data(train_years, test_year):
    """Load and prepare data"""
    loader = CVELoader('data/raw')
    
    # Load training data
    train_df = loader.load_years(train_years[0], train_years[1])
    
    # Load test data
    test_df = loader.load_year(test_year)
    
    # Build preprocessor on training data
    preprocessor = TextPreprocessor()
    preprocessor.build_vocab(train_df['description'].tolist())
    
    # Build label encoders
    label_manager = LabelManager()
    train_df = label_manager.fit(train_df)
    train_df = label_manager.transform(train_df)
    test_df = label_manager.transform(test_df)
    
    # Encode texts
    train_x = [preprocessor.encode(text) for text in train_df['description']]
    test_x = [preprocessor.encode(text) for text in test_df['description']]
    
    # Create datasets
    train_dataset = TensorDataset(
        torch.tensor(train_x),
        torch.tensor(train_df['type_label'].values),
        torch.tensor(train_df['severity_label'].values),
        torch.tensor(train_df['cwe_label'].values)
    )
    
    test_dataset = TensorDataset(
        torch.tensor(test_x),
        torch.tensor(test_df['type_label'].values),
        torch.tensor(test_df['severity_label'].values),
        torch.tensor(test_df['cwe_label'].values)
    )
    
    # Split train into train/val
    train_size = int(Config.TRAIN_VAL_SPLIT * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE)
    
    return train_loader, val_loader, test_loader, preprocessor, label_manager

def train_model(model_name, train_years, test_year, epochs=10):
    """Train a specific model"""
    print(f"\n{'='*60}")
    print(f"Training {model_name.upper()}")
    print(f"{'='*60}\n")
    
    # Prepare data
    train_loader, val_loader, test_loader, preprocessor, label_manager = prepare_data(train_years, test_year)
    
    vocab_size = len(preprocessor.vocab)
    num_types = len(label_manager.type_encoder.classes_)
    num_severities = len(label_manager.severity_encoder.classes_)
    num_cwes = len(label_manager.cwe_encoder.classes_)
    
    print(f"Vocab size: {vocab_size}")
    print(f"Classes: {num_types} types, {num_severities} severities, {num_cwes} CWEs\n")
    
    # Create model
    encoders = {
        'cnn': lambda: CNNEncoder(vocab_size),
        'lstm': lambda: LSTMEncoder(vocab_size),
        'gru': lambda: GRUEncoder(vocab_size),
        'rcnn': lambda: RCNNEncoder(vocab_size),
        'textgcn': lambda: TextGCNEncoder(vocab_size)
    }
    
    if model_name not in encoders:
        raise ValueError(f"Unknown model: {model_name}")
    
    encoder = encoders[model_name]()
    model = MultiTaskModel(encoder, num_types, num_severities, num_cwes)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Train
    trainer = Trainer(model, device=device, lr=Config.LEARNING_RATE)
    trainer.fit(train_loader, val_loader, epochs=epochs, model_name=model_name)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_metrics = trainer.evaluate(test_loader)
    print(f"Test Results:")
    print(f"  Accuracy - Type: {test_metrics['accuracy_type']:.3f}, "
          f"Severity: {test_metrics['accuracy_severity']:.3f}, "
          f"CWE: {test_metrics['accuracy_cwe']:.3f}")
    print(f"  F1-Score - Type: {test_metrics['f1_type']:.3f}, "
          f"Severity: {test_metrics['f1_severity']:.3f}, "
          f"CWE: {test_metrics['f1_cwe']:.3f}")
    print(f"  Precision - Type: {test_metrics['precision_type']:.3f}, "
          f"Severity: {test_metrics['precision_severity']:.3f}, "
          f"CWE: {test_metrics['precision_cwe']:.3f}")
    print(f"  Recall - Type: {test_metrics['recall_type']:.3f}, "
          f"Severity: {test_metrics['recall_severity']:.3f}, "
          f"CWE: {test_metrics['recall_cwe']:.3f}")
    
    # Generate confusion matrices
    print("\nGenerating confusion matrices...")
    trainer.plot_confusion_matrices(test_loader, label_manager, save_dir=f'analytics/{model_name}')
    
    # Save preprocessor and labels
    Path('checkpoints').mkdir(exist_ok=True)
    preprocessor.save('checkpoints/preprocessor.pkl')
    label_manager.save('checkpoints/labels.pkl')
    
    print(f"\n{model_name.upper()} training complete!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train vulnerability triage models')
    parser.add_argument('--model', type=str, required=True, 
                       choices=['cnn', 'lstm', 'gru', 'rcnn', 'textgcn', 'all'],
                       help='Model to train')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--train-start', type=int, default=2023, help='Training start year')
    parser.add_argument('--train-end', type=int, default=2025, help='Training end year')
    parser.add_argument('--test-year', type=int, default=2026, help='Test year')
    
    args = parser.parse_args()
    
    if args.model == 'all':
        for model_name in ['cnn', 'lstm', 'gru', 'rcnn', 'textgcn']:
            train_model(model_name, (args.train_start, args.train_end), args.test_year, args.epochs)
    else:
        train_model(args.model, (args.train_start, args.train_end), args.test_year, args.epochs)
