"""
Evaluation metrics for volume expansion prediction
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Dict, Tuple
import matplotlib.pyplot as plt


def evaluate_volume_prediction(predictions: np.ndarray,
                              targets: np.ndarray) -> Dict[str, float]:
    """
    Compute evaluation metrics for volume expansion prediction
    
    Args:
        predictions: Model predictions [n_samples, sequence_length]
        targets: Ground truth [n_samples, sequence_length]
    
    Returns:
        Dictionary of metrics
    """
    # Flatten for overall metrics
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    metrics = {
        'mae': mean_absolute_error(target_flat, pred_flat),
        'mse': mean_squared_error(target_flat, pred_flat),
        'rmse': np.sqrt(mean_squared_error(target_flat, pred_flat)),
    }
    
    # Per-step metrics (across all samples)
    step_maes = []
    step_rmses = []
    for step in range(predictions.shape[1]):
        step_mae = mean_absolute_error(targets[:, step], predictions[:, step])
        step_rmse = np.sqrt(mean_squared_error(targets[:, step], predictions[:, step]))
        step_maes.append(step_mae)
        step_rmses.append(step_rmse)
    
    metrics['step_maes'] = step_maes
    metrics['step_rmses'] = step_rmses
    metrics['final_step_mae'] = step_maes[-1]  # Most important: final expansion
    
    # Monotonicity check
    monotonicity_scores = []
    for i in range(predictions.shape[0]):
        pred_seq = predictions[i]
        # Check if sequence is monotonically increasing
        diffs = np.diff(pred_seq)
        monotonicity = np.mean(diffs >= -0.01)  # Allow small tolerance
        monotonicity_scores.append(monotonicity)
    
    metrics['monotonicity'] = np.mean(monotonicity_scores)
    
    # Expansion ratio accuracy
    expansion_ratios_pred = predictions[:, -1] / predictions[:, 0]
    expansion_ratios_target = targets[:, -1] / targets[:, 0]
    
    metrics['expansion_ratio_mae'] = mean_absolute_error(
        expansion_ratios_target, expansion_ratios_pred
    )
    
    return metrics


def plot_expansion_curves(predictions: np.ndarray,
                          targets: np.ndarray,
                          lithiation_steps: np.ndarray = None,
                          save_path: str = None,
                          n_samples: int = 5):
    """
    Plot volume expansion curves for sample materials
    
    Args:
        predictions: Model predictions [n_samples, sequence_length]
        targets: Ground truth [n_samples, sequence_length]
        lithiation_steps: Lithiation levels (0 to 1)
        save_path: Path to save figure
        n_samples: Number of samples to plot
    """
    if lithiation_steps is None:
        lithiation_steps = np.linspace(0, 1, predictions.shape[1])
    
    fig, axes = plt.subplots(1, min(n_samples, predictions.shape[0]), 
                            figsize=(5*min(n_samples, predictions.shape[0]), 5))
    
    if n_samples == 1:
        axes = [axes]
    
    for i in range(min(n_samples, predictions.shape[0])):
        ax = axes[i] if n_samples > 1 else axes[0]
        
        ax.plot(lithiation_steps, targets[i], 'o-', label='Ground Truth', linewidth=2)
        ax.plot(lithiation_steps, predictions[i], 's--', label='Prediction', linewidth=2)
        ax.set_xlabel('Lithiation Level')
        ax.set_ylabel('Volume')
        ax.set_title(f'Material {i+1}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def compute_expansion_failure_points(predictions: np.ndarray,
                                    max_expansion: float = 0.3) -> np.ndarray:
    """
    Identify failure points where expansion exceeds threshold
    
    Args:
        predictions: Volume predictions [n_samples, sequence_length]
        max_expansion: Maximum allowed expansion ratio
    
    Returns:
        Failure points (lithiation levels) [n_samples]
    """
    base_volumes = predictions[:, 0]
    expansion_ratios = (predictions - base_volumes[:, np.newaxis]) / base_volumes[:, np.newaxis]
    
    failure_points = np.full(predictions.shape[0], np.nan)
    
    for i in range(predictions.shape[0]):
        exceeds_threshold = expansion_ratios[i] > max_expansion
        if np.any(exceeds_threshold):
            failure_idx = np.where(exceeds_threshold)[0][0]
            failure_points[i] = failure_idx / predictions.shape[1]
    
    return failure_points

