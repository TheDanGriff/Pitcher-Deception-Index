"""
Contrastive learning model for pitch deception.

This module implements a Siamese neural network to learn embeddings
that capture deceptive pitch patterns through contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupShuffleSplit
import pickle

logger = logging.getLogger(__name__)


class PitchDataset(Dataset):
    """Dataset for pitch pairs contrastive learning."""
    
    def __init__(self, pairs_df: pd.DataFrame, feature_cols: List[str], 
                 scaler: Optional[StandardScaler] = None,
                 pairwise_cols: Optional[List[str]] = None,
                 pair_scaler: Optional[StandardScaler] = None):
        self.pairs_df = pairs_df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.pairwise_cols = pairwise_cols or []
        
        # Prepare per-pitch features (already centered upstream). Ensure exact column selection.
        features_t = self.pairs_df[[f"{col}_t" for col in feature_cols]].values
        features_t1 = self.pairs_df[[f"{col}_t1" for col in feature_cols]].values
        
        # Prepare pairwise engineered features (no suffix)
        pair_features = None
        if self.pairwise_cols:
            pair_features = self.pairs_df[self.pairwise_cols].values
        
        # Scale per-pitch features
        if scaler is None:
            self.scaler = StandardScaler()
            features_t = self.scaler.fit_transform(features_t)
            features_t1 = self.scaler.transform(features_t1)
        else:
            self.scaler = scaler
            features_t = self.scaler.transform(features_t)
            features_t1 = self.scaler.transform(features_t1)
        
        # Scale pairwise features with a separate scaler
        if self.pairwise_cols:
            if pair_scaler is None:
                self.pair_scaler = StandardScaler()
                pair_features_scaled = self.pair_scaler.fit_transform(pair_features)
            else:
                self.pair_scaler = pair_scaler
                pair_features_scaled = self.pair_scaler.transform(pair_features)
            # Concatenate pairwise features to both sides (shared context)
            features_t = np.concatenate([features_t, pair_features_scaled], axis=1)
            features_t1 = np.concatenate([features_t1, pair_features_scaled], axis=1)
        else:
            self.pair_scaler = None
        
        # Convert to tensors
        self.features_t = torch.FloatTensor(features_t)
        self.features_t1 = torch.FloatTensor(features_t1)
        
        # Create labels for contrastive learning
        self.labels = self._create_contrastive_labels()
    
    def _create_contrastive_labels(self) -> torch.Tensor:
        """Create labels for contrastive learning based on deception potential."""
        
        # Use engineered tunnel features to create positive/negative pairs
        early_sim = self.pairs_df['velocity_cosine_similarity'].values
        late_div = self.pairs_df['plate_location_distance'].values
        
        # High deception: similar early + different late
        deception_score = early_sim * late_div
        
        # Create binary labels (1 = deceptive pair, 0 = non-deceptive)
        threshold = np.percentile(deception_score, 70)  # Top 30% as positive
        labels = (deception_score >= threshold).astype(int)
        
        return torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.pairs_df)
    
    def __getitem__(self, idx):
        return {
            'features_t': self.features_t[idx],
            'features_t1': self.features_t1[idx],
            'label': self.labels[idx],
            'pitcher': self.pairs_df.iloc[idx]['pitcher_t'],
            'pair_id': idx
        }


class PitchEncoder(nn.Module):
    """Improved Siamese encoder for pitch features with better regularization."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        super(PitchEncoder, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3 if i < len(hidden_dims) - 1 else 0.1)  # Higher dropout in early layers
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.encoder = nn.Sequential(*layers)
        
        # Initialize weights properly
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        return self.encoder(x)


class ContrastiveModel(nn.Module):
    """Contrastive learning model for pitch deception."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int, 
                 temperature: float = 0.07):
        super(ContrastiveModel, self).__init__()
        
        # Encoder maps to an intermediate representation
        self.encoder = PitchEncoder(input_dim, hidden_dims, hidden_dims[-1])
        # Projection head: 2-layer MLP to output embedding dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_dims[-1], 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, output_dim)
        )
        self.temperature = temperature
        
    def forward(self, features_t, features_t1):
        # Encode both pitches
        h_t = self.encoder(features_t)
        h_t1 = self.encoder(features_t1)
        # Projection head
        z_t = self.proj(h_t)
        z_t1 = self.proj(h_t1)
        
        # Normalize embeddings
        z_t = F.normalize(z_t, p=2, dim=1)
        z_t1 = F.normalize(z_t1, p=2, dim=1)
        
        return z_t, z_t1
    
    def compute_similarity(self, z_t, z_t1):
        """Compute cosine similarity between embeddings."""
        return torch.sum(z_t * z_t1, dim=1)
    
    def contrastive_loss(self, z_t, z_t1, labels):
        """Compute InfoNCE contrastive loss."""
        
        # Compute similarities
        sim = self.compute_similarity(z_t, z_t1)
        
        # Scale by temperature
        sim = sim / self.temperature
        
        # Convert to probabilities
        probs = torch.sigmoid(sim)
        
        # Binary cross-entropy loss
        loss = F.binary_cross_entropy(probs, labels.float())
        
        return loss, probs


class ContrastiveTrainer:
    """Trainer for contrastive learning model."""
    
    def __init__(self, config_path: str = "config/base.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.contrastive_config = self.config['contrastive']
        self.paths = self.config['paths']
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
    
    def prepare_data(self, pairs_df: pd.DataFrame) -> Tuple[DataLoader, DataLoader, StandardScaler]:
        """Prepare data loaders for training."""
        
        logger.info("Preparing data for contrastive learning...")
        
        # Define feature columns consistently (strict list)
        feature_cols = [
            'release_pos_x', 'release_pos_y', 'release_pos_z',
            'release_speed', 'vx0', 'vy0', 'vz0', 'ax', 'ay', 'az',
            'pfx_x', 'pfx_z', 'plate_x', 'plate_z'
        ]
        # Add key engineered tunnel features (pairwise, no suffix)
        pairwise_cols = [
            'release_distance', 'release_distance_3d', 'velocity_cosine_similarity',
            'plate_location_distance', 'movement_distance', 'plate_x_diff', 'plate_z_diff',
            'early_trajectory_similarity', 'tunnel_score', 'tunnel_score_advanced',
            'late_surprise', 'pitch_type_change', 'zone_change'
        ]
        # Keep only available pairwise columns
        pairwise_cols = [c for c in pairwise_cols if c in pairs_df.columns]
        
        # Ensure only expected per-pitch columns are used
        available_cols = [col for col in feature_cols if f"{col}_t" in pairs_df.columns and f"{col}_t1" in pairs_df.columns]
        logger.info(f"Per-pitch features used ({len(available_cols)}): {available_cols}")
        logger.info(f"Pairwise engineered features used ({len(pairwise_cols)}): {pairwise_cols}")
        
        # Store columns
        self.feature_cols = available_cols
        self.pairwise_cols = pairwise_cols
        
        # Per-pitcher mean centering to improve invariance (apply to both t and t1 sides)
        def center_groupwise(df: pd.DataFrame, side: str) -> pd.DataFrame:
            pitcher_col = f"pitcher_{side}"
            for col in available_cols:
                col_name = f"{col}_{side}"
                if col_name in df.columns and pitcher_col in df.columns:
                    df[col_name] = df[col_name] - df.groupby(pitcher_col)[col_name].transform('mean')
            return df
        pairs_df = center_groupwise(pairs_df, 't')
        pairs_df = center_groupwise(pairs_df, 't1')

        # Pitcher-disjoint split for validation
        groups = pairs_df['pitcher_t'].values
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=self.config['seed'])
        train_idx, val_idx = next(gss.split(pairs_df, groups=groups, y=None))
        train_df = pairs_df.iloc[train_idx].reset_index(drop=True)
        val_df = pairs_df.iloc[val_idx].reset_index(drop=True)
        
        # Create datasets with separate scalers
        train_dataset = PitchDataset(train_df, available_cols, scaler=None, pairwise_cols=pairwise_cols, pair_scaler=None)
        val_dataset = PitchDataset(val_df, available_cols, scaler=train_dataset.scaler, pairwise_cols=pairwise_cols, pair_scaler=train_dataset.pair_scaler)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.contrastive_config['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.contrastive_config['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        logger.info(f"Training samples: {len(train_dataset):,}")
        logger.info(f"Validation samples: {len(val_dataset):,}")
        logger.info(f"Final input dimension: {train_dataset.features_t.shape[1]}")
        
        return train_loader, val_loader, (train_dataset.scaler, train_dataset.pair_scaler)
    
    def train_model(self, pairs_df: pd.DataFrame) -> ContrastiveModel:
        """Train the contrastive learning model."""
        
        logger.info("Starting contrastive learning training...")
        
        # Prepare data
        train_loader, val_loader, scalers = self.prepare_data(pairs_df)
        scaler, pair_scaler = scalers
        
        # Create model
        input_dim = train_loader.dataset.features_t.shape[1]
        hidden_dims = [128, 64]
        output_dim = self.contrastive_config['emb_dim']
        
        model = ContrastiveModel(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            temperature=self.contrastive_config['temperature']
        ).to(self.device)
        
        # Setup optimizer with learning rate scheduling
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.contrastive_config['learning_rate'],
            weight_decay=float(self.contrastive_config.get('weight_decay', 1e-4))
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.3, patience=3, verbose=True, min_lr=1e-6
        )
        
        # Training loop with improved early stopping
        best_val_loss = float('inf')
        patience = 3  # Tight patience; stop when val stops improving
        patience_counter = 0
        
        for epoch in range(self.contrastive_config['epochs']):
            # Training
            model.train()
            train_loss = 0.0
            
            for batch in train_loader:
                features_t = batch['features_t'].to(self.device)
                features_t1 = batch['features_t1'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                
                z_t, z_t1 = model(features_t, features_t1)
                loss, probs = model.contrastive_loss(z_t, z_t1, labels)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    features_t = batch['features_t'].to(self.device)
                    features_t1 = batch['features_t1'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    z_t, z_t1 = model(features_t, features_t1)
                    loss, probs = model.contrastive_loss(z_t, z_t1, labels)
                    
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            logger.info(f"Epoch {epoch+1}/{self.contrastive_config['epochs']}: "
                        f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model and scalers
                self._save_model(model, scaler, pair_scaler, epoch)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info("Early stopping triggered")
                    break
        
        # Load best model
        model = self._load_model()
        
        logger.info("Contrastive learning training completed")
        return model
    
    def _save_model(self, model: ContrastiveModel, scaler: StandardScaler, pair_scaler: Optional[StandardScaler], epoch: int):
        """Save model and scalers."""
        
        model_path = Path(self.paths['models']) / "contrastive_model.pth"
        scaler_path = Path(self.paths['models']) / "contrastive_scaler.pkl"
        pair_scaler_path = Path(self.paths['models']) / "contrastive_pair_scaler.pkl"
        feature_info_path = Path(self.paths['models']) / "contrastive_features.pkl"
        
        torch.save(model.state_dict(), model_path)
        
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        if pair_scaler is not None:
            with open(pair_scaler_path, 'wb') as f:
                pickle.dump(pair_scaler, f)
        
        # Save feature information
        feature_info = {
            'feature_cols': self.feature_cols,
            'pairwise_cols': getattr(self, 'pairwise_cols', [])
        }
        with open(feature_info_path, 'wb') as f:
            pickle.dump(feature_info, f)
        
        logger.info(f"Saved model at epoch {epoch}")
    
    def _infer_feature_lists(self, pairs_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """Infer per-pitch and pairwise feature lists from the dataframe."""
        # Per-pitch raw kinematic features
        feature_cols = [
            'release_pos_x', 'release_pos_y', 'release_pos_z',
            'release_speed', 'vx0', 'vy0', 'vz0', 'ax', 'ay', 'az',
            'pfx_x', 'pfx_z', 'plate_x', 'plate_z'
        ]
        # Pairwise engineered features
        pairwise_cols = [
            'release_distance', 'release_distance_3d', 'velocity_cosine_similarity',
            'plate_location_distance', 'movement_distance', 'plate_x_diff', 'plate_z_diff',
            'early_trajectory_similarity', 'tunnel_score', 'tunnel_score_advanced',
            'late_surprise', 'pitch_type_change', 'zone_change'
        ]
        available_cols = [c for c in feature_cols if f"{c}_t" in pairs_df.columns and f"{c}_t1" in pairs_df.columns]
        pairwise_cols = [c for c in pairwise_cols if c in pairs_df.columns]
        self.feature_cols = available_cols
        self.pairwise_cols = pairwise_cols
        logger.info(f"Per-pitch features used ({len(available_cols)}): {available_cols}")
        logger.info(f"Pairwise engineered features used ({len(pairwise_cols)}): {pairwise_cols}")
        return available_cols, pairwise_cols

    def continue_training(self, pairs_df: pd.DataFrame, extra_epochs: int = 5) -> ContrastiveModel:
        """Continue training from an existing checkpoint without refitting scalers."""
        logger.info("Continuing contrastive learning training from checkpoint...")
        # Infer feature lists (in case feature file missing)
        self._infer_feature_lists(pairs_df)
        
        # Per-pitcher centering like in prepare_data
        def center_groupwise(df: pd.DataFrame, side: str) -> pd.DataFrame:
            pitcher_col = f"pitcher_{side}"
            for col in self.feature_cols:
                col_name = f"{col}_{side}"
                if col_name in df.columns and pitcher_col in df.columns:
                    df[col_name] = df[col_name] - df.groupby(pitcher_col)[col_name].transform('mean')
            return df
        pairs_df = center_groupwise(pairs_df, 't')
        pairs_df = center_groupwise(pairs_df, 't1')
        
        # Load existing scalers
        scaler_path = Path(self.paths['models']) / "contrastive_scaler.pkl"
        pair_scaler_path = Path(self.paths['models']) / "contrastive_pair_scaler.pkl"
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        pair_scaler = None
        if pair_scaler_path.exists():
            with open(pair_scaler_path, 'rb') as f:
                pair_scaler = pickle.load(f)
        
        # Build datasets with existing scalers
        train_dataset = PitchDataset(pairs_df, self.feature_cols, scaler=scaler, pairwise_cols=self.pairwise_cols, pair_scaler=pair_scaler)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.contrastive_config['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        # Load model using current feature lists
        model = self._load_model()
        
        # Optimizer and scheduler
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.contrastive_config['learning_rate'],
            weight_decay=float(self.contrastive_config.get('weight_decay', 1e-4))
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.3, patience=2, verbose=True, min_lr=1e-6
        )
        
        # Continue training
        best_loss = float('inf')
        for epoch in range(extra_epochs):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                features_t = batch['features_t'].to(self.device)
                features_t1 = batch['features_t1'].to(self.device)
                labels = batch['label'].to(self.device)
                optimizer.zero_grad()
                z_t, z_t1 = model(features_t, features_t1)
                loss, _ = model.contrastive_loss(z_t, z_t1, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            epoch_loss = running_loss / max(len(train_loader), 1)
            logger.info(f"Continue Epoch {epoch+1}/{extra_epochs}: Train Loss: {epoch_loss:.4f}")
            scheduler.step(epoch_loss)
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                # Save model and feature info
                self._save_model(model, train_dataset.scaler, train_dataset.pair_scaler, epoch)
        logger.info("Continue training completed")
        return model

    def _load_model(self) -> ContrastiveModel:
        """Load the best model."""
        
        model_path = Path(self.paths['models']) / "contrastive_model.pth"
        feature_info_path = Path(self.paths['models']) / "contrastive_features.pkl"
        
        # Load feature information if available, otherwise use pre-set lists
        if feature_info_path.exists():
            with open(feature_info_path, 'rb') as f:
                feature_info = pickle.load(f)
            self.feature_cols = feature_info['feature_cols']
            self.pairwise_cols = feature_info['pairwise_cols']
        else:
            # If not set yet, infer minimal defaults
            if not hasattr(self, 'feature_cols'):
                self.feature_cols = [
                    'release_pos_x', 'release_pos_y', 'release_pos_z',
                    'release_speed', 'vx0', 'vy0', 'vz0', 'ax', 'ay', 'az',
                    'pfx_x', 'pfx_z', 'plate_x', 'plate_z'
                ]
            if not hasattr(self, 'pairwise_cols'):
                self.pairwise_cols = []
        
        # Use stored feature columns for consistent dimensions
        input_dim = len(self.feature_cols) + len(self.pairwise_cols)
        hidden_dims = self.contrastive_config.get('hidden_dims', [128, 64])
        output_dim = self.contrastive_config['emb_dim']
        
        model = ContrastiveModel(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            temperature=self.contrastive_config['temperature']
        ).to(self.device)
        
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        
        return model

    def generate_embeddings(self, model: ContrastiveModel, pairs_df: pd.DataFrame) -> np.ndarray:
        """Generate embeddings for all pitch pairs."""
        
        logger.info("Generating embeddings...")
        
        # Load scalers
        scaler_path = Path(self.paths['models']) / "contrastive_scaler.pkl"
        pair_scaler_path = Path(self.paths['models']) / "contrastive_pair_scaler.pkl"
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        if pair_scaler_path.exists():
            with open(pair_scaler_path, 'rb') as f:
                pair_scaler = pickle.load(f)
        else:
            pair_scaler = None
        
        # Columns used during training
        feature_cols = self.feature_cols
        pairwise_cols = getattr(self, 'pairwise_cols', [])
        
        # Prepare per-pitch features
        x_t = scaler.transform(pairs_df[[f"{col}_t" for col in feature_cols]].values)
        x_t1 = scaler.transform(pairs_df[[f"{col}_t1" for col in feature_cols]].values)
        
        # Prepare pairwise features and concatenate
        if pairwise_cols:
            pair_feats = pairs_df[pairwise_cols].values
            pair_feats = pair_scaler.transform(pair_feats)
            x_t = np.concatenate([x_t, pair_feats], axis=1)
            x_t1 = np.concatenate([x_t1, pair_feats], axis=1)
        
        # Convert to tensors
        features_t = torch.FloatTensor(x_t).to(self.device)
        features_t1 = torch.FloatTensor(x_t1).to(self.device)
        
        # Generate embeddings
        model.eval()
        with torch.no_grad():
            z_t, z_t1 = model(features_t, features_t1)
            similarities = model.compute_similarity(z_t, z_t1)
        
        return similarities.cpu().numpy()
    
    def evaluate_model(self, model: ContrastiveModel, pairs_df: pd.DataFrame) -> Dict[str, float]:
        """Comprehensive model evaluation with multiple metrics."""
        
        logger.info("Evaluating model performance...")
        
        # Load scalers
        scaler_path = Path(self.paths['models']) / "contrastive_scaler.pkl"
        pair_scaler_path = Path(self.paths['models']) / "contrastive_pair_scaler.pkl"
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        if pair_scaler_path.exists():
            with open(pair_scaler_path, 'rb') as f:
                pair_scaler = pickle.load(f)
        else:
            pair_scaler = None
        
        # Columns used during training
        feature_cols = self.feature_cols
        pairwise_cols = getattr(self, 'pairwise_cols', [])
        logger.info(f"Eval: using {len(feature_cols)} per-pitch features and {len(pairwise_cols)} pairwise features")
        
        # Prepare features
        logger.info("Eval: scaling features...")
        x_t = scaler.transform(pairs_df[[f"{col}_t" for col in feature_cols]].values)
        x_t1 = scaler.transform(pairs_df[[f"{col}_t1" for col in feature_cols]].values)
        
        if pairwise_cols:
            pair_feats = pairs_df[pairwise_cols].values
            pair_feats = pair_scaler.transform(pair_feats)
            x_t = np.concatenate([x_t, pair_feats], axis=1)
            x_t1 = np.concatenate([x_t1, pair_feats], axis=1)
        
        # Convert to tensors
        features_t = torch.FloatTensor(x_t).to(self.device)
        features_t1 = torch.FloatTensor(x_t1).to(self.device)
        
        # Generate embeddings and similarities
        logger.info("Eval: generating embeddings and cosine similarities...")
        model.eval()
        with torch.no_grad():
            z_t, z_t1 = model(features_t, features_t1)
            similarities = model.compute_similarity(z_t, z_t1)
        
        similarities = similarities.cpu().numpy()
        
        # Create ground truth labels using engineered features
        logger.info("Eval: computing ground-truth deception labels (70th percentile threshold)...")
        early_sim = pairs_df['velocity_cosine_similarity'].values
        late_div = pairs_df['plate_location_distance'].values
        deception_score = early_sim * late_div
        threshold = np.percentile(deception_score, 70)
        y_true = (deception_score >= threshold).astype(int)
        
        # Convert similarities to probabilities
        y_pred_proba = torch.sigmoid(torch.FloatTensor(similarities)).numpy()
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Calculate metrics
        logger.info("Eval: computing scalar metrics (accuracy, precision, recall, f1, AUC, PR-AUC, R2)...")
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, r2_score
        )
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y_true, y_pred_proba),
            'auc_pr': average_precision_score(y_true, y_pred_proba),
            'r2': r2_score(y_true, similarities)
        }
        
        # Retrieval metrics (memory-safe)
        logger.info("Eval: computing retrieval metrics (Recall@k, MAP@k) with memory-safe k-nearest neighbors...")
        recall_at_k = self._calculate_recall_at_k(z_t.cpu().numpy(), z_t1.cpu().numpy(), y_true, k_values=[1, 5, 10])
        metrics.update(recall_at_k)
        
        map_score = self._calculate_map(z_t.cpu().numpy(), z_t1.cpu().numpy(), y_true, top_k_neighbors=200)
        metrics['map'] = map_score
        
        logger.info("Model evaluation results:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def _calculate_recall_at_k(self, embeddings_t: np.ndarray, embeddings_t1: np.ndarray, 
                              labels: np.ndarray, k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """Calculate Recall@k for nearest neighbor retrieval using limited neighbors to reduce memory."""
        
        from sklearn.neighbors import NearestNeighbors
        k_max = max(k_values)
        # Use cosine metric; restrict neighbors to k_max
        logger.info(f"Recall@k: fitting NearestNeighbors (k_max={k_max}) on {len(embeddings_t1):,} items...")
        nn = NearestNeighbors(n_neighbors=k_max, metric='cosine', algorithm='brute')
        nn.fit(embeddings_t1)
        logger.info("Recall@k: querying neighbors...")
        distances, indices = nn.kneighbors(embeddings_t, n_neighbors=k_max)
        
        recall_scores = {}
        logger.info("Recall@k: aggregating results...")
        for k in k_values:
            # top-k slice
            topk_indices = indices[:, :k]
            # For positive queries, check if any neighbor is positive
            pos_mask = labels == 1
            if np.any(pos_mask):
                neighbor_labels = labels[topk_indices]
                recalls = np.any(neighbor_labels[pos_mask] == 1, axis=1)
                recall_scores[f'recall_at_{k}'] = float(np.mean(recalls))
            else:
                recall_scores[f'recall_at_{k}'] = 0.0
        return recall_scores
    
    def _calculate_map(self, embeddings_t: np.ndarray, embeddings_t1: np.ndarray, 
                      labels: np.ndarray, top_k_neighbors: int = 200, max_queries: int = 10000) -> float:
        """Calculate Mean Average Precision@k for retrieval using limited neighbors and optional query subsampling."""
        
        from sklearn.neighbors import NearestNeighbors
        n_queries = embeddings_t.shape[0]
        # Subsample positive queries to bound compute
        pos_indices = np.where(labels == 1)[0]
        if len(pos_indices) > max_queries:
            rng = np.random.default_rng(42)
            pos_indices = rng.choice(pos_indices, size=max_queries, replace=False)
        logger.info(f"MAP@{top_k_neighbors}: fitting NearestNeighbors on {len(embeddings_t1):,} items; evaluating {len(pos_indices):,} positive queries...")
        
        nn = NearestNeighbors(n_neighbors=min(top_k_neighbors, len(embeddings_t1)), metric='cosine', algorithm='brute')
        nn.fit(embeddings_t1)
        
        # Query in batches to reduce memory
        batch_size = 2000
        aps = []
        for start in range(0, len(pos_indices), batch_size):
            end = min(start + batch_size, len(pos_indices))
            batch_idx = pos_indices[start:end]
            distances, indices = nn.kneighbors(embeddings_t[batch_idx], n_neighbors=min(top_k_neighbors, len(embeddings_t1)))
            retrieved_labels = labels[indices]
            # Compute AP per query
            for rl in retrieved_labels:
                precisions = []
                relevant_count = 0
                for j, lab in enumerate(rl):
                    if lab == 1:
                        relevant_count += 1
                        precisions.append(relevant_count / (j + 1))
                aps.append(float(np.mean(precisions)) if precisions else 0.0)
        return float(np.mean(aps)) if aps else 0.0


def main():
    """CLI entry point for contrastive learning training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train contrastive learning model")
    parser.add_argument("--season", type=int, required=True, help="Season to process")
    parser.add_argument("--config", default="config/base.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load pairs data
    pairs_path = Path("data/processed") / f"pairs_{args.season}.parquet"
    pairs_df = pd.read_parquet(pairs_path)
    
    # Train model
    trainer = ContrastiveTrainer(args.config)
    model = trainer.train_model(pairs_df)
    
    # Generate embeddings
    similarities = trainer.generate_embeddings(model, pairs_df)
    
    # Save similarities
    pairs_df['learned_similarity'] = similarities
    output_path = Path("data/processed") / f"pairs_with_embeddings_{args.season}.parquet"
    pairs_df.to_parquet(output_path, index=False)
    
    print(f"Training completed. Generated embeddings for {len(pairs_df):,} pitch pairs")


if __name__ == "__main__":
    main()
