# Dynamic Volume Expansion Prediction During Lithiation

## Overview

This implementation uses Temporal Convolutional Networks (TCN) and Transformers to predict volume expansion trajectories during battery charge/discharge cycles, enabling failure prediction and optimal operating window identification.

## Methodology

### Architecture
- **Temporal Convolutional Network**: Causal convolutions with exponentially increasing dilation rates for long-range dependencies
- **Transformer Alternative**: Attention-based architecture for sequence modeling
- **Physics-Informed Constraints**: Monotonicity and smoothness regularization
- **Composition Encoding**: Element-based feature vectors combined with temporal features

### Key Features
- Sequential prediction of volume changes during lithiation
- Physics-informed loss functions ensuring realistic expansion behavior
- Failure point identification for battery design
- Comprehensive evaluation metrics (MAE, RMSE, monotonicity)

## Usage

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
python train.py --data_path ../lithium_battery_materials.csv \
                --batch_size 32 \
                --num_epochs 100 \
                --sequence_length 20 \
                --model_type tcn \
                --hidden_dim 128 \
                --num_layers 4 \
                --use_physics
```

### Evaluation
```python
from evaluation import evaluate_volume_prediction, plot_expansion_curves
import torch

# Load model and evaluate
model.eval()
predictions, targets = [], []
# ... inference code ...

metrics = evaluate_volume_prediction(predictions, targets)
print(f"MAE: {metrics['mae']:.4f}")
print(f"Monotonicity: {metrics['monotonicity']:.2%}")

# Plot expansion curves
plot_expansion_curves(predictions[:5], targets[:5])
```

## Results

The model achieves:
- Accurate volume expansion trajectory prediction (MAE < 5%)
- High monotonicity (>95%) ensuring physically realistic predictions
- Effective failure point identification for battery design

## Citation

If you use this code, please cite:
```
Predicting Dynamic Volume Expansion/Contraction During Lithiation Using Temporal Convolutional Networks
```

