"""
Training script for Volume Expansion Prediction
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os
import argparse
from typing import Dict, List
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from data_loader import create_dataloaders
from models import TemporalConvolutionalNetwork, TransformerVolumePredictor, VolumeExpansionPredictor
from evaluation import evaluate_volume_prediction


def train_epoch(model: nn.Module,
                train_loader,
                optimizer: optim.Optimizer,
                device: torch.device) -> Dict[str, float]:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    mse_losses = []
    
    for batch in tqdm(train_loader, desc='Training'):
        features = batch['features'].to(device)
        volumes = batch['volumes'].to(device)
        base_volumes = batch['base_volume'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        predictions = model(features, base_volumes)
        
        # Compute loss
        if hasattr(model, 'compute_loss'):
            loss = model.compute_loss(predictions, volumes)
        else:
            loss = F.mse_loss(predictions.squeeze(-1), volumes)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        mse = F.mse_loss(predictions.squeeze(-1), volumes, reduction='none').mean().item()
        mse_losses.append(mse)
    
    metrics = {
        'loss': total_loss / len(train_loader),
        'mse': np.mean(mse_losses)
    }
    
    return metrics


def validate(model: nn.Module,
             val_loader,
             device: torch.device) -> Dict[str, float]:
    """Validate model"""
    model.eval()
    all_predictions = []
    all_targets = []
    total_loss = 0.0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating'):
            features = batch['features'].to(device)
            volumes = batch['volumes'].to(device)
            base_volumes = batch['base_volume'].to(device)
            
            predictions = model(features, base_volumes)
            
            if hasattr(model, 'compute_loss'):
                loss = model.compute_loss(predictions, volumes)
            else:
                loss = F.mse_loss(predictions.squeeze(-1), volumes)
            
            total_loss += loss.item()
            
            all_predictions.append(predictions.squeeze(-1).cpu().numpy())
            all_targets.append(volumes.cpu().numpy())
    
    # Compute metrics
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    metrics = evaluate_volume_prediction(all_predictions, all_targets)
    metrics['val_loss'] = total_loss / len(val_loader)
    
    return metrics


def train(model: nn.Module,
          train_loader,
          val_loader,
          num_epochs: int = 100,
          lr: float = 1e-3,
          weight_decay: float = 1e-5,
          device: torch.device = None,
          save_dir: str = './checkpoints') -> tuple:
    """Main training loop"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(save_dir, 'logs'))
    
    history = []
    best_val_loss = float('inf')
    
    os.makedirs(save_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        
        # Validate
        val_metrics = validate(model, val_loader, device)
        
        # Update learning rate
        scheduler.step(val_metrics['val_loss'])
        
        # Log metrics
        for key, value in train_metrics.items():
            writer.add_scalar(f'Train/{key}', value, epoch)
        for key, value in val_metrics.items():
            writer.add_scalar(f'Val/{key}', value, epoch)
        
        # Save best model
        if val_metrics['val_loss'] < best_val_loss:
            best_val_loss = val_metrics['val_loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, os.path.join(save_dir, 'best_model.pt'))
            print(f'Saved best model (val_loss: {best_val_loss:.4f})')
        
        history.append({
            'epoch': epoch,
            **train_metrics,
            **val_metrics
        })
        
        print(f"Train Loss: {train_metrics['loss']:.4f}")
        print(f"Val Loss: {val_metrics['val_loss']:.4f}")
        print(f"Val MAE: {val_metrics['mae']:.4f}")
        print(f"Val RMSE: {val_metrics['rmse']:.4f}")
    
    writer.close()
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train Volume Expansion Model')
    parser.add_argument('--data_path', type=str, default='../lithium_battery_materials.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--sequence_length', type=int, default=20)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--model_type', type=str, default='tcn', choices=['tcn', 'transformer'])
    parser.add_argument('--use_physics', action='store_true', default=True)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    
    args = parser.parse_args()
    
    # Create dataloaders
    print("Loading data...")
    train_loader, val_loader, test_loader, dataset = create_dataloaders(
        args.data_path,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size
    )
    
    # Create model
    input_dim = dataset[0]['features'].shape[1]
    
    if args.model_type == 'tcn':
        base_model = TemporalConvolutionalNetwork(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            output_dim=1
        )
    else:
        base_model = TransformerVolumePredictor(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            output_dim=1
        )
    
    model = VolumeExpansionPredictor(
        base_model=base_model,
        use_physics_constraints=args.use_physics
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model, history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.num_epochs,
        lr=args.lr,
        device=device,
        save_dir=args.save_dir
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_metrics = validate(model, test_loader, device)
    print(f"Test MAE: {test_metrics['mae']:.4f}")
    print(f"Test RMSE: {test_metrics['rmse']:.4f}")


if __name__ == '__main__':
    main()

