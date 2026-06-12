"""
Data Loader for Volume Expansion Prediction
Handles temporal sequences for lithiation/delithiation cycles
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import ast
from typing import List, Tuple, Dict, Optional
import pickle


class VolumeExpansionDataset(Dataset):
    """
    Dataset for predicting volume expansion during lithiation
    Creates synthetic temporal sequences from material properties
    """
    
    def __init__(self,
                 data_path: str,
                 sequence_length: int = 20,
                 max_lithiation: float = 1.0,
                 use_scaler: bool = True,
                 scaler_path: Optional[str] = None):
        """
        Args:
            data_path: Path to CSV file
            sequence_length: Length of lithiation sequence
            max_lithiation: Maximum Li concentration (normalized)
            use_scaler: Whether to normalize features
            scaler_path: Path to save/load scaler
        """
        self.data_path = data_path
        self.sequence_length = sequence_length
        self.max_lithiation = max_lithiation
        self.use_scaler = use_scaler
        
        # Load data
        self.df = pd.read_csv(data_path)
        self._preprocess_data()
        
        # Create element embeddings
        self.element_to_idx = self._create_element_mapping()
        
        # Feature scalers
        if use_scaler:
            self.feature_scaler = RobustScaler()
            self.volume_scaler = RobustScaler()
            self._fit_scalers()
            if scaler_path:
                self._save_scalers(scaler_path)
    
    def _preprocess_data(self):
        """Clean and prepare data"""
        # Remove missing values
        required_cols = ['elements', 'volume', 'density', 'formation_energy_per_atom', 
                         'n_elements', 'contains_transition_metal']
        self.df = self.df.dropna(subset=required_cols)
        
        # Parse elements
        self.df['elements'] = self.df['elements'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
        
        # Filter valid entries
        self.df = self.df[self.df['elements'].apply(
            lambda x: isinstance(x, list) and len(x) > 0
        )]
        
        print(f"Loaded {len(self.df)} materials")
    
    def _create_element_mapping(self) -> Dict[str, int]:
        """Create element to index mapping"""
        all_elements = set()
        for elements in self.df['elements']:
            all_elements.update(elements)
        
        element_list = sorted(list(all_elements))
        return {elem: idx for idx, elem in enumerate(element_list)}
    
    def _fit_scalers(self):
        """Fit scalers for features and volume"""
        # Feature scaling
        feature_cols = ['n_elements', 'contains_transition_metal', 'density',
                       'formation_energy_per_atom']
        features = self.df[feature_cols].values
        self.feature_scaler.fit(features)
        
        # Volume scaling
        volumes = self.df[['volume']].values
        self.volume_scaler.fit(volumes)
    
    def _save_scalers(self, path: str):
        """Save scalers"""
        with open(path, 'wb') as f:
            pickle.dump({
                'feature_scaler': self.feature_scaler,
                'volume_scaler': self.volume_scaler,
                'element_to_idx': self.element_to_idx
            }, f)
    
    def _create_composition_vector(self, elements: List[str]) -> np.ndarray:
        """Create composition feature vector"""
        vec = np.zeros(len(self.element_to_idx))
        for elem in elements:
            if elem in self.element_to_idx:
                vec[self.element_to_idx[elem]] = 1.0
        return vec
    
    def _simulate_lithiation_sequence(self, 
                                     base_volume: float,
                                     density: float,
                                     formation_energy: float,
                                     n_elements: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate volume expansion sequence during lithiation
        Uses physics-informed model based on material properties
        """
        # Lithiation steps (0 to max_lithiation)
        lithiation_steps = np.linspace(0, self.max_lithiation, self.sequence_length)
        
        # Physics-informed volume expansion model
        # Volume expansion depends on:
        # 1. Base volume (larger volumes expand more)
        # 2. Density (denser materials expand less)
        # 3. Formation energy (more stable = less expansion)
        # 4. Number of elements (complexity affects expansion)
        
        # Expansion coefficient (learnable in real scenario)
        expansion_coeff = (
            0.1 * (base_volume / np.abs(base_volume).max()) +  # Volume effect
            0.05 * (1.0 - density / np.abs(density).max()) +   # Density effect
            0.03 * (1.0 - formation_energy / np.abs(formation_energy).max()) +  # Stability
            0.02 * (n_elements / 10.0)  # Complexity
        )
        
        # Volume expansion: V(x) = V0 * (1 + alpha * x^beta)
        # where x is lithiation level, alpha is expansion coefficient
        alpha = np.clip(expansion_coeff, 0.01, 0.5)  # Reasonable expansion range
        beta = 1.5  # Non-linear expansion
        
        volumes = base_volume * (1 + alpha * (lithiation_steps ** beta))
        
        # Features at each step
        features = []
        for step in lithiation_steps:
            # Feature vector: [lithiation_level, base_features...]
            step_features = np.array([
                step,
                base_volume,
                density,
                formation_energy,
                float(n_elements)
            ])
            features.append(step_features)
        
        return np.array(features), volumes
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Base material properties
        base_volume = row['volume']
        density = row['density']
        formation_energy = row['formation_energy_per_atom']
        n_elements = row['n_elements']
        elements = row['elements']
        
        # Composition vector
        composition_vec = self._create_composition_vector(elements)
        
        # Simulate lithiation sequence
        features, volumes = self._simulate_lithiation_sequence(
            base_volume, density, formation_energy, n_elements
        )
        
        # Scale features and volumes
        if self.use_scaler:
            features_scaled = self.feature_scaler.transform(features)
            volumes_scaled = self.volume_scaler.transform(volumes.reshape(-1, 1)).flatten()
        else:
            features_scaled = features
            volumes_scaled = volumes
        
        # Combine composition with temporal features
        # Expand composition vector to match sequence length
        composition_expanded = np.tile(composition_vec, (self.sequence_length, 1))
        
        # Final feature: [composition | temporal_features]
        final_features = np.concatenate([composition_expanded, features_scaled], axis=1)
        
        return {
            'features': torch.tensor(final_features, dtype=torch.float32),
            'volumes': torch.tensor(volumes_scaled, dtype=torch.float32),
            'base_volume': torch.tensor([base_volume], dtype=torch.float32),
            'material_id': row['material_id'],
            'formula': row['formula_pretty']
        }


def create_dataloaders(data_path: str,
                      sequence_length: int = 20,
                      batch_size: int = 32,
                      train_ratio: float = 0.8,
                      val_ratio: float = 0.1,
                      num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader, VolumeExpansionDataset]:
    """
    Create train/val/test dataloaders
    
    Returns:
        train_loader, val_loader, test_loader, dataset
    """
    # Create dataset
    dataset = VolumeExpansionDataset(data_path, sequence_length=sequence_length)
    
    # Split dataset
    n_total = len(dataset)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)
    
    indices = np.random.permutation(n_total)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train+n_val]
    test_indices = indices[n_train+n_val:]
    
    # Create subsets
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader, dataset

