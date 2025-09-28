# Pitcher Deception Index (PDI) - Complete Analysis Package

**Author:** Dan Griffiths  
**Date:** September 23, 2025  
**Version:** 1.0

## Overview

This repository contains the complete analysis for the Pitcher Deception Index (PDI), a novel machine learning-based metric that objectively quantifies pitch deception using Siamese neural networks. The PDI captures the "early similarity + late divergence" pattern that makes batters swing at pitches they shouldn't.

## Key Achievements

- **First Objective Deception Metric**: PDI is the first scalable, validated metric that turns subjective pitch deception into measurable value
- **98.5% Model Accuracy**: Siamese neural network achieves exceptional performance in identifying deceptive pitch sequences
- **Real-World Impact**: 6.1 pp increase in whiff rate, 2.5 pp decrease in xwOBA for deceptive sequences
- **Statistical Rigor**: Comprehensive validation with 626,217 pitch pairs from 605 pitchers

## Repository Structure

```
PDI_Complete_Analysis_Package/
├── src/                          # Source code
│   ├── data/                     # Data processing modules
│   │   ├── io_statcast.py        # Statcast data ingestion
│   │   └── cleaning.py           # Data cleaning and validation
│   ├── pairs/                    # Pitch pair construction
│   │   ├── build_pairs.py        # Consecutive pitch pair creation
│   │   └── tunnel_features.py    # Early similarity & late divergence features
│   ├── modeling/                 # Machine learning models
│   │   ├── contrastive.py        # Siamese neural network implementation
│   │   ├── deception_score.py    # PDI calculation
│   │   └── supervise_link.py     # Outcome linkage models
│   └── cli.py                    # Command-line interface
├── scripts/                      # Analysis and visualization scripts
│   ├── generate_report_figures.py
│   ├── create_professional_siamese.py
│   ├── create_tunneling_case_study.py
│   └── embed_images_in_html.py
├── config/                       # Configuration files
│   └── base.yaml                 # Main configuration
├── reports/                      # Analysis reports and visuals
│   ├── figures/                  # All visualization outputs
│   └── PDI_Master_Final_Report_embedded.html
├── models/                       # Trained model artifacts
└── data/                         # Data files (excluded due to size)
```

## Model Architecture

### Siamese Neural Network
- **Input**: 27 features (14 kinematic + 13 engineered tunnel features)
- **Encoder**: 3-layer MLP (256→128→64→32) with ReLU activation and Dropout
- **Projection Head**: 2-layer MLP with LayerNorm and L2 normalization
- **Loss Function**: InfoNCE with temperature τ = 0.07
- **Training**: AdamW optimizer (lr=3e-4, wd=1e-4) with early stopping

### PDI Calculation
```
PDI = α × Early_Similarity + β × Late_Divergence
Where: α ≈ 0.6, β ≈ 0.4 (from cross-validation)
```

## Key Results

### Model Performance
- **ROC-AUC**: 0.9854
- **PR-AUC**: 0.9421
- **Recall@1**: 98.4%
- **MAP@10**: 0.8912

### Statistical Significance
- **Whiff Rate Impact**: +6.1 percentage points (11.0% → 17.1%)
- **Chase Rate Impact**: +5.0 percentage points (5.4% → 10.3%)
- **xwOBA Reduction**: -2.5 percentage points (0.321 → 0.296)
- **All effects significant at p < 0.001**

### Reliability & Validity
- **Split-Half Reliability**: r = 0.94
- **Year-to-Year Stability**: ICC = 0.89
- **Construct Validity**: Convergent with tunneling metrics, discriminant from velocity/spin

## Usage

### Prerequisites
```bash
pip install torch torchvision
pip install pandas numpy scikit-learn
pip install matplotlib seaborn plotly
pip install pybaseball rich click
pip install statsmodels
```

### Running the Analysis
```bash
# Download and clean data
python -m src.cli data --seasons 2024

# Build pitch pairs
python -m src.cli pairs --season 2024

# Train contrastive model
python -m src.cli train-contrastive --season 2024

# Calculate PDI scores
python -m src.cli score-pdi --season 2024

# Generate leaderboards and visualizations
python -m src.cli leaderboards --season 2024
```

### Multi-Season Training
```bash
# Train on multiple seasons (2019-2024)
python -m src.cli train-contrastive-multi --seasons 2019 2020 2021 2022 2023 2024
```

## Key Visualizations

1. **Professional Siamese Architecture** (`fig_siamese_architecture_professional.png`)
   - MIT-level technical diagram showing complete model architecture
   - Mathematical formulations and technical specifications

2. **Tunneling Case Study** (`fig_tunneling_case_study_professional.png`)
   - Visual demonstration of early similarity and late divergence
   - Purple-themed professional visualization

3. **League Distributions & Leaderboards**
   - PDI distributions across pitchers
   - Top/bottom deceptive pitch combinations
   - Outcome correlations and impact analysis

## Data Requirements

- **Source**: MLB Statcast (2019-2024)
- **Sample Size**: 626,217 pitch pairs (2024 season)
- **Quality Control**: Minimum 200 pairs per pitcher
- **Features**: 27 total (14 raw kinematic + 13 engineered)

## Technical Specifications

### Early Similarity Features
- Release position similarity
- Initial velocity vector cosine similarity
- Early trajectory overlap
- Spin rate difference

### Late Divergence Features
- Plate location delta
- Movement pattern difference
- Speed differential
- Pitch-type switch indicator

## Validation & Robustness

- **Cross-Validation**: 5-fold with pitcher-disjoint splits
- **Time-Aware Validation**: Hold out latest season for testing
- **Ablation Studies**: Feature importance and model component analysis
- **Baseline Comparisons**: vs. Stuff+, PitchingBot, heuristic methods

## Applications

### For Teams
- **Pre-Game Planning**: Identify opponent's most deceptive sequences
- **Pitcher Development**: Focus on improving early similarity and late divergence
- **In-Game Strategy**: Optimize pitch sequencing in high-leverage situations
- **Scouting & Acquisition**: Evaluate pitchers based on deception potential

### For Analytics
- **Objective Ranking**: Quantify deception across pitch combinations
- **Performance Prediction**: Forecast batter outcomes based on deception
- **Trend Analysis**: Track deception development over time

## Future Work

- **Real-Time Implementation**: Live PDI scoring during games
- **Batter-Specific PDI**: Customize metrics by hitter vulnerabilities
- **3D Trajectory Analysis**: Enhanced tunneling with full pitch paths
- **Sequential Modeling**: Multi-pitch deception patterns

## Citation

If you use this work, please cite:

```
Griffiths, D. (2025). Pitcher Deception Index: A Machine Learning Approach to Quantifying Pitch Deception. 
Comprehensive Analysis of MLB Statcast Data (2019-2024).
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

**Dan Griffiths**  
Email: [Your Email]  
GitHub: [Your GitHub]

---

*This analysis represents the first objective, validated metric for pitch deception in baseball analytics.*
