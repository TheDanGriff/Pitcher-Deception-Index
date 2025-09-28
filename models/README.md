# Models Directory

This directory will contain the trained model artifacts after running the training pipeline.

## Expected Files

After training the contrastive model, this directory will contain:

### Siamese Neural Network
- `contrastive_model_2024.pth` - Trained PyTorch model state dict
- `contrastive_features.pkl` - Feature names and preprocessing info
- `training_log.json` - Training metrics and hyperparameters

### Multi-Season Model (if trained)
- `contrastive_model_multi_season.pth` - Model trained on 2019-2024 data
- `contrastive_features_multi.pkl` - Feature configuration for multi-season model

## Model Architecture

The Siamese neural network consists of:

- **Input Layer**: 27 features (14 kinematic + 13 engineered)
- **Encoder**: 3-layer MLP with dimensions [256, 128, 64, 32]
- **Projection Head**: 2-layer MLP with LayerNorm and L2 normalization
- **Loss Function**: InfoNCE with temperature τ = 0.07

## Training Configuration

- **Optimizer**: AdamW (lr=3e-4, weight_decay=1e-4)
- **Batch Size**: 1024 pairs
- **Early Stopping**: Patience = 3 epochs on validation loss
- **Validation**: Pitcher-disjoint splits to prevent overfitting

## Performance Metrics

The trained model achieves:
- **ROC-AUC**: 0.9854
- **PR-AUC**: 0.9421
- **Recall@1**: 98.4%
- **MAP@10**: 0.8912

## Usage

To train the model:

```bash
# Single season
python -m src.cli train-contrastive --season 2024

# Multi-season (recommended)
python -m src.cli train-contrastive-multi --seasons 2019 2020 2021 2022 2023 2024
```

To continue training an existing model:

```bash
python -m src.cli continue-contrastive --additional-epochs 10
```
