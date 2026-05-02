"""
Training Visualization Utility
===============================
Parse training logs and generate graphs showing:
    - Loss curves (training vs validation)
    - F1 score curves (per task)
    - Model comparison
    - Training time analysis

Usage:
    # Single model
    python utils/plot_training.py --log logs/train_cnn_2024-01-15_10-30-45.txt
    
    # Compare multiple models
    python utils/plot_training.py --compare \
        --logs logs/train_cnn_*.txt logs/train_lstm_*.txt logs/train_bert_*.txt
    
    # Custom output directory
    python utils/plot_training.py --log logs/train_cnn_*.txt --output plots/
"""

import argparse
import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Set matplotlib style
plt.style.use('seaborn-v0_8-darkgrid')


def parse_log_file(log_path: str) -> Dict:
    """
    Parse a training log file and extract metrics.
    
    Args:
        log_path (str): Path to log file
    
    Returns:
        Dict containing:
            - model_name: str
            - epochs: List[int]
            - train_loss: List[float]
            - val_loss: List[float]
            - vuln_f1: List[float]
            - sev_f1: List[float]
            - cwe_f1: List[float]
            - avg_f1: List[float]
            - epoch_times: List[float]
            - final_metrics: Dict
    """
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Extract model name
    model_match = re.search(r'model=(\w+)', content)
    model_name = model_match.group(1) if model_match else 'unknown'
    
    # Extract epoch data
    epoch_pattern = r'Epoch (\d+)/\d+\s+train_loss=([\d.]+)\s+val_loss=([\d.]+)\s+vuln_f1=([\d.]+)\s+sev_f1=([\d.]+)\s+cwe_f1=([\d.]+)\s+avg_f1=([\d.]+)\s+\(([\d.]+)s\)'
    
    epochs = []
    train_loss = []
    val_loss = []
    vuln_f1 = []
    sev_f1 = []
    cwe_f1 = []
    avg_f1 = []
    epoch_times = []
    
    for match in re.finditer(epoch_pattern, content):
        epochs.append(int(match.group(1)))
        train_loss.append(float(match.group(2)))
        val_loss.append(float(match.group(3)))
        vuln_f1.append(float(match.group(4)))
        sev_f1.append(float(match.group(5)))
        cwe_f1.append(float(match.group(6)))
        avg_f1.append(float(match.group(7)))
        epoch_times.append(float(match.group(8)))
    
    # Extract final test metrics
    final_metrics = {}
    final_pattern = r'(\w+)\s+acc=([\d.]+)\s+macro_f1=([\d.]+)'
    for match in re.finditer(final_pattern, content):
        task = match.group(1)
        final_metrics[task] = {
            'accuracy': float(match.group(2)),
            'macro_f1': float(match.group(3))
        }
    
    # Extract best validation F1
    best_val_match = re.search(r'Best validation avg_f1\s*:\s*([\d.]+)', content)
    best_val_f1 = float(best_val_match.group(1)) if best_val_match else max(avg_f1) if avg_f1 else 0.0
    
    # Extract training time
    time_match = re.search(r'Training wall-clock\s*:\s*[\d:]+\s*\(([\d.]+)s\)', content)
    total_time = float(time_match.group(1)) if time_match else sum(epoch_times)
    
    return {
        'model_name': model_name,
        'epochs': epochs,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'vuln_f1': vuln_f1,
        'sev_f1': sev_f1,
        'cwe_f1': cwe_f1,
        'avg_f1': avg_f1,
        'epoch_times': epoch_times,
        'final_metrics': final_metrics,
        'best_val_f1': best_val_f1,
        'total_time': total_time,
    }


def plot_loss_curves(data: Dict, output_path: str):
    """
    Plot training and validation loss curves.
    
    Args:
        data: Parsed log data
        output_path: Where to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = data['epochs']
    ax.plot(epochs, data['train_loss'], 'b-', label='Training Loss', linewidth=2, marker='o')
    ax.plot(epochs, data['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'{data["model_name"].upper()} - Loss Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add best epoch marker
    best_epoch = epochs[np.argmin(data['val_loss'])]
    best_loss = min(data['val_loss'])
    ax.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, label=f'Best Epoch ({best_epoch})')
    ax.plot(best_epoch, best_loss, 'g*', markersize=15)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_f1_curves(data: Dict, output_path: str):
    """
    Plot F1 score curves for all tasks.
    
    Args:
        data: Parsed log data
        output_path: Where to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    epochs = data['epochs']
    ax.plot(epochs, data['vuln_f1'], 'b-', label='Vulnerability Type F1', linewidth=2, marker='o')
    ax.plot(epochs, data['sev_f1'], 'r-', label='Severity F1', linewidth=2, marker='s')
    ax.plot(epochs, data['cwe_f1'], 'g-', label='CWE F1', linewidth=2, marker='^')
    ax.plot(epochs, data['avg_f1'], 'k-', label='Average F1', linewidth=3, marker='D')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title(f'{data["model_name"].upper()} - F1 Score Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.0])
    
    # Add best epoch marker
    best_epoch = epochs[np.argmax(data['avg_f1'])]
    best_f1 = max(data['avg_f1'])
    ax.axvline(x=best_epoch, color='purple', linestyle='--', alpha=0.5)
    ax.plot(best_epoch, best_f1, 'purple', marker='*', markersize=15)
    ax.text(best_epoch, best_f1 + 0.02, f'Best: {best_f1:.4f}', 
            ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_combined_metrics(data: Dict, output_path: str):
    """
    Plot combined view: loss and F1 on same figure.
    
    Args:
        data: Parsed log data
        output_path: Where to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    epochs = data['epochs']
    
    # Loss subplot
    ax1.plot(epochs, data['train_loss'], 'b-', label='Training Loss', linewidth=2, marker='o')
    ax1.plot(epochs, data['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Curves', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # F1 subplot
    ax2.plot(epochs, data['vuln_f1'], 'b-', label='Vuln Type', linewidth=2, marker='o')
    ax2.plot(epochs, data['sev_f1'], 'r-', label='Severity', linewidth=2, marker='s')
    ax2.plot(epochs, data['cwe_f1'], 'g-', label='CWE', linewidth=2, marker='^')
    ax2.plot(epochs, data['avg_f1'], 'k-', label='Average', linewidth=3, marker='D')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('F1 Score', fontsize=12)
    ax2.set_title('F1 Score Curves', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.0])
    
    fig.suptitle(f'{data["model_name"].upper()} - Training Metrics', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_model_comparison(all_data: List[Dict], output_dir: str):
    """
    Compare multiple models on the same plots.
    
    Args:
        all_data: List of parsed log data from different models
        output_dir: Directory to save plots
    """
    colors = ['b', 'r', 'g', 'orange', 'purple', 'brown', 'pink']
    markers = ['o', 's', '^', 'D', 'v', '<', '>']
    
    # Plot 1: Loss comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, data in enumerate(all_data):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]
        ax.plot(data['epochs'], data['val_loss'], 
                color=color, marker=marker, linewidth=2,
                label=f"{data['model_name'].upper()}")
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Loss', fontsize=12)
    ax.set_title('Model Comparison - Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    loss_path = os.path.join(output_dir, 'model_comparison_loss.png')
    plt.tight_layout()
    plt.savefig(loss_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {loss_path}")
    
    # Plot 2: F1 comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, data in enumerate(all_data):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]
        ax.plot(data['epochs'], data['avg_f1'], 
                color=color, marker=marker, linewidth=2,
                label=f"{data['model_name'].upper()}")
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Average F1 Score', fontsize=12)
    ax.set_title('Model Comparison - Average F1 Score', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.0])
    
    f1_path = os.path.join(output_dir, 'model_comparison_f1.png')
    plt.tight_layout()
    plt.savefig(f1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {f1_path}")
    
    # Plot 3: Final metrics bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    model_names = [d['model_name'].upper() for d in all_data]
    best_f1s = [d['best_val_f1'] for d in all_data]
    
    bars = ax.bar(model_names, best_f1s, color=colors[:len(all_data)], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Best Validation F1', fontsize=12)
    ax.set_title('Model Comparison - Best F1 Scores', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    bar_path = os.path.join(output_dir, 'model_comparison_best_f1.png')
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {bar_path}")
    
    # Plot 4: Training time comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    times_hours = [d['total_time'] / 3600 for d in all_data]
    
    bars = ax.bar(model_names, times_hours, color=colors[:len(all_data)], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Training Time (hours)', fontsize=12)
    ax.set_title('Model Comparison - Training Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}h',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    time_path = os.path.join(output_dir, 'model_comparison_time.png')
    plt.tight_layout()
    plt.savefig(time_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {time_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate training visualization graphs')
    parser.add_argument('--log', type=str, help='Path to single log file (supports wildcards)')
    parser.add_argument('--logs', nargs='+', help='Paths to multiple log files for comparison')
    parser.add_argument('--compare', action='store_true', help='Compare multiple models')
    parser.add_argument('--output', type=str, default='plots/', help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    if args.compare and args.logs:
        # Compare multiple models
        print("📊 Comparing multiple models...")
        all_data = []
        for log_pattern in args.logs:
            for log_file in glob.glob(log_pattern):
                print(f"  Parsing: {log_file}")
                data = parse_log_file(log_file)
                all_data.append(data)
        
        if all_data:
            plot_model_comparison(all_data, args.output)
            print(f"\n✅ Generated {len(all_data)} model comparison plots in {args.output}")
        else:
            print("❌ No log files found!")
    
    elif args.log:
        # Single model plots
        log_files = glob.glob(args.log)
        if not log_files:
            print(f"❌ No log files found matching: {args.log}")
            return
        
        for log_file in log_files:
            print(f"\n📊 Processing: {log_file}")
            data = parse_log_file(log_file)
            model_name = data['model_name']
            
            # Generate plots
            loss_path = os.path.join(args.output, f'{model_name}_loss_curve.png')
            f1_path = os.path.join(args.output, f'{model_name}_f1_curves.png')
            combined_path = os.path.join(args.output, f'{model_name}_combined.png')
            
            plot_loss_curves(data, loss_path)
            plot_f1_curves(data, f1_path)
            plot_combined_metrics(data, combined_path)
            
            print(f"\n✅ Generated 3 plots for {model_name.upper()} in {args.output}")
            print(f"   Best Validation F1: {data['best_val_f1']:.4f}")
            print(f"   Training Time: {data['total_time']/3600:.2f} hours")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
