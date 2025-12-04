"""
Visualization module for evaluation results.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_method_comparison(comparison: Dict, output_dir: str = None):
    """
    Plot comparison of different retrieval methods.
    
    Args:
        comparison: Dictionary of method comparison results
        output_dir: Directory to save plots
    """
    methods = list(comparison.keys())
    
    # Extract metrics
    map_scores = [comparison[m]['mean_average_precision'] for m in methods]
    query_times = [comparison[m]['avg_query_time_ms'] for m in methods]
    
    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot MAP scores
    axes[0].bar(methods, map_scores, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'])
    axes[0].set_ylabel('Mean Average Precision (MAP)')
    axes[0].set_title('Retrieval Quality Comparison')
    axes[0].set_ylim(0, max(map_scores) * 1.2)
    
    # Add value labels
    for i, v in enumerate(map_scores):
        axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
    
    # Plot query times
    axes[1].bar(methods, query_times, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'])
    axes[1].set_ylabel('Average Query Time (ms)')
    axes[1].set_title('Query Performance Comparison')
    
    # Add value labels
    for i, v in enumerate(query_times):
        axes[1].text(i, v + 0.5, f'{v:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'method_comparison.png'), dpi=300, bbox_inches='tight')
        print(f"Saved plot to {os.path.join(output_dir, 'method_comparison.png')}")
    
    plt.show()


def plot_precision_recall_curve(comparison: Dict, k_values: List[int], output_dir: str = None):
    """
    Plot precision-recall curves for different methods.
    
    Args:
        comparison: Dictionary of method comparison results
        k_values: List of k values
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {'boolean': '#3498db', 'tfidf': '#e74c3c', 'bm25': '#2ecc71', 'hybrid': '#f39c12'}
    
    # Plot Precision@K
    for method, metrics in comparison.items():
        precisions = [metrics.get(f'avg_P@{k}', 0) for k in k_values]
        axes[0].plot(k_values, precisions, marker='o', label=method, color=colors.get(method, 'gray'))
    
    axes[0].set_xlabel('K')
    axes[0].set_ylabel('Precision@K')
    axes[0].set_title('Precision at Different K Values')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot Recall@K
    for method, metrics in comparison.items():
        recalls = [metrics.get(f'avg_R@{k}', 0) for k in k_values]
        axes[1].plot(k_values, recalls, marker='o', label=method, color=colors.get(method, 'gray'))
    
    axes[1].set_xlabel('K')
    axes[1].set_ylabel('Recall@K')
    axes[1].set_title('Recall at Different K Values')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'precision_recall_curves.png'), dpi=300, bbox_inches='tight')
        print(f"Saved plot to {os.path.join(output_dir, 'precision_recall_curves.png')}")
    
    plt.show()


def plot_performance_metrics(performance: Dict, output_dir: str = None):
    """
    Plot performance metrics.
    
    Args:
        performance: Performance metrics dictionary
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Query time distribution (simulated from stats)
    mean = performance['avg_query_time_ms']
    std = performance['std_query_time_ms']
    
    # Create histogram-like visualization
    metrics = ['Avg', 'Median', 'Min', 'Max']
    values = [
        performance['avg_query_time_ms'],
        performance['median_query_time_ms'],
        performance['min_query_time_ms'],
        performance['max_query_time_ms']
    ]
    
    axes[0].bar(metrics, values, color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
    axes[0].set_ylabel('Time (ms)')
    axes[0].set_title('Query Time Statistics')
    
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.5, f'{v:.2f}', ha='center', va='bottom')
    
    # Resource usage
    resources = ['Memory\n(MB)', 'Index Size\n(MB)']
    values = [performance['memory_usage_mb'], performance['index_size_mb']]
    
    axes[1].bar(resources, values, color=['#9b59b6', '#1abc9c'])
    axes[1].set_ylabel('Size (MB)')
    axes[1].set_title('Resource Usage')
    
    for i, v in enumerate(values):
        axes[1].text(i, v + 1, f'{v:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'performance_metrics.png'), dpi=300, bbox_inches='tight')
        print(f"Saved plot to {os.path.join(output_dir, 'performance_metrics.png')}")
    
    plt.show()


if __name__ == "__main__":
    print("Visualization module")
