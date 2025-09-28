"""
Pitcher Deception Index (PDI) scoring system.

This module combines learned embeddings from contrastive learning with
engineered tunnel features to create comprehensive PDI scores.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve
import pickle

logger = logging.getLogger(__name__)


class PDIScorer:
    """Pitcher Deception Index scoring system."""
    
    def __init__(self, config_path: str = "config/base.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.pdi_config = self.config['pdi']
        self.paths = self.config['paths']
        
        # Load scaler if available
        self.scaler = None
        scaler_path = Path(self.paths['models']) / "contrastive_scaler.pkl"
        if scaler_path.exists():
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
    
    def calculate_engineered_pdi(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate PDI using engineered features only.
        
        Args:
            pairs_df: DataFrame with pitch pairs and tunnel features
            
        Returns:
            DataFrame with engineered PDI scores
        """
        logger.info("Calculating engineered PDI scores...")
        
        # Early similarity features (higher = more similar)
        early_sim_features = [
            'velocity_cosine_similarity',
            'early_trajectory_similarity',
            'tunnel_consistency'
        ]
        
        # Late divergence features (higher = more different)
        late_div_features = [
            'plate_location_distance',
            'movement_distance',
            'speed_difference_normalized',
            'late_surprise'
        ]
        
        # Calculate weighted scores
        alpha_early = self.pdi_config['alpha_early']
        beta_late = self.pdi_config['beta_late']
        
        # Early similarity score (normalize to [0,1])
        early_scores = []
        for feature in early_sim_features:
            if feature in pairs_df.columns:
                # Normalize feature to [0,1]
                feature_norm = (pairs_df[feature] - pairs_df[feature].min()) / (
                    pairs_df[feature].max() - pairs_df[feature].min() + 1e-8
                )
                early_scores.append(feature_norm)
        
        if early_scores:
            pairs_df['early_similarity_score'] = np.mean(early_scores, axis=0)
        else:
            pairs_df['early_similarity_score'] = 0.5
        
        # Late divergence score (normalize to [0,1])
        late_scores = []
        for feature in late_div_features:
            if feature in pairs_df.columns:
                # Normalize feature to [0,1]
                feature_norm = (pairs_df[feature] - pairs_df[feature].min()) / (
                    pairs_df[feature].max() - pairs_df[feature].min() + 1e-8
                )
                late_scores.append(feature_norm)
        
        if late_scores:
            pairs_df['late_divergence_score'] = np.mean(late_scores, axis=0)
        else:
            pairs_df['late_divergence_score'] = 0.5
        
        # Combined engineered PDI
        pairs_df['pdi_engineered'] = (
            alpha_early * pairs_df['early_similarity_score'] + 
            beta_late * pairs_df['late_divergence_score']
        )
        
        # Deception potential (interaction term)
        pairs_df['deception_potential'] = (
            pairs_df['early_similarity_score'] * pairs_df['late_divergence_score']
        )
        
        logger.info("Engineered PDI calculation completed")
        return pairs_df
    
    def calculate_learned_pdi(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate PDI using learned embeddings from contrastive learning.
        
        Args:
            pairs_df: DataFrame with pitch pairs and learned similarities
            
        Returns:
            DataFrame with learned PDI scores
        """
        logger.info("Calculating learned PDI scores...")
        
        if 'learned_similarity' not in pairs_df.columns:
            logger.warning("No learned similarities found. Using engineered features only.")
            return pairs_df
        
        # Normalize learned similarity to [0,1]
        learned_sim = pairs_df['learned_similarity']
        pairs_df['learned_similarity_norm'] = (learned_sim - learned_sim.min()) / (
            learned_sim.max() - learned_sim.min() + 1e-8
        )
        
        # Use learned similarity as early similarity component
        pairs_df['pdi_learned'] = pairs_df['learned_similarity_norm']
        
        logger.info("Learned PDI calculation completed")
        return pairs_df
    
    def calculate_hybrid_pdi(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate hybrid PDI combining engineered and learned features.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            
        Returns:
            DataFrame with hybrid PDI scores
        """
        logger.info("Calculating hybrid PDI scores...")
        
        # Ensure we have both engineered and learned components
        if 'pdi_engineered' not in pairs_df.columns:
            pairs_df = self.calculate_engineered_pdi(pairs_df)
        
        if 'pdi_learned' not in pairs_df.columns:
            pairs_df = self.calculate_learned_pdi(pairs_df)
        
        # Weighted combination (can be tuned)
        weight_engineered = 0.4
        weight_learned = 0.6
        
        pairs_df['pdi_hybrid'] = (
            weight_engineered * pairs_df['pdi_engineered'] + 
            weight_learned * pairs_df['pdi_learned']
        )
        
        # Add deception potential from engineered features
        pairs_df['pdi_final'] = (
            0.7 * pairs_df['pdi_hybrid'] + 
            0.3 * pairs_df['deception_potential']
        )

        # Apply reporting scale from config (default 1 if missing)
        scale = float(self.pdi_config.get('scale', 1.0))
        pairs_df['pdi_final'] = pairs_df['pdi_final'] * scale
        pairs_df['pdi_engineered'] = pairs_df['pdi_engineered'] * scale
        if 'pdi_learned' in pairs_df.columns:
            pairs_df['pdi_learned'] = pairs_df['pdi_learned'] * scale
        
        logger.info("Hybrid PDI calculation completed")
        return pairs_df
    
    def calculate_pitcher_pdi(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate pitcher-level PDI statistics.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            DataFrame with pitcher-level PDI statistics
        """
        logger.info("Calculating pitcher-level PDI statistics...")
        
        # Group by pitcher
        pitcher_stats = pairs_df.groupby('pitcher_t').agg({
            'pdi_final': ['mean', 'std', 'min', 'max', 'median'],
            'pdi_engineered': ['mean', 'std'],
            'pdi_learned': ['mean', 'std'],
            'deception_potential': ['mean', 'std'],
            'early_similarity_score': ['mean', 'std'],
            'late_divergence_score': ['mean', 'std'],
            'whiff_t1': ['mean', 'sum'],
            'chase_t1': ['mean', 'sum'],
            'weak_contact_t1': ['mean', 'sum'],
            'xwoba_t1': ['mean', 'std'],
            'rv100_t1': ['mean', 'std']
        }).round(4)
        
        # Flatten column names
        pitcher_stats.columns = ['_'.join(col).strip() for col in pitcher_stats.columns]
        pitcher_stats = pitcher_stats.reset_index()
        
        # Add pair counts
        pair_counts = pairs_df.groupby('pitcher_t').size().reset_index(name='total_pairs')
        pitcher_stats = pitcher_stats.merge(pair_counts, left_on='pitcher_t', right_on='pitcher_t')
        
        # Filter by minimum pairs threshold
        min_pairs = self.config['min_pairs']
        pitcher_stats = pitcher_stats[pitcher_stats['total_pairs'] >= min_pairs]
        
        # Calculate PDI percentiles
        pitcher_stats['pdi_percentile'] = pitcher_stats['pdi_final_mean'].rank(pct=True)
        
        # Sort by PDI
        pitcher_stats = pitcher_stats.sort_values('pdi_final_mean', ascending=False)
        
        logger.info(f"Calculated PDI statistics for {len(pitcher_stats)} pitchers")
        
        return pitcher_stats
    
    def calculate_pitch_sequence_pdi(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate PDI statistics by pitch sequence type.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            DataFrame with pitch sequence PDI statistics
        """
        logger.info("Calculating pitch sequence PDI statistics...")
        
        # Create pitch sequence labels
        pairs_df['pitch_sequence'] = (
            pairs_df['pitch_type_t'] + '→' + pairs_df['pitch_type_t1']
        )
        
        # Group by pitch sequence
        sequence_stats = pairs_df.groupby('pitch_sequence').agg({
            'pdi_final': ['mean', 'std', 'count'],
            'pdi_engineered': ['mean', 'std'],
            'pdi_learned': ['mean', 'std'],
            'deception_potential': ['mean', 'std'],
            'whiff_t1': ['mean', 'sum'],
            'chase_t1': ['mean', 'sum'],
            'weak_contact_t1': ['mean', 'sum'],
            'xwoba_t1': ['mean', 'std']
        }).round(4)
        
        # Flatten column names
        sequence_stats.columns = ['_'.join(col).strip() for col in sequence_stats.columns]
        sequence_stats = sequence_stats.reset_index()
        
        # Filter by minimum count
        min_count = 50
        sequence_stats = sequence_stats[sequence_stats['pdi_final_count'] >= min_count]
        
        # Sort by PDI
        sequence_stats = sequence_stats.sort_values('pdi_final_mean', ascending=False)
        
        logger.info(f"Calculated PDI statistics for {len(sequence_stats)} pitch sequences")
        
        return sequence_stats
    
    def validate_pdi(self, pairs_df: pd.DataFrame) -> Dict[str, float]:
        """
        Validate PDI scores against known outcomes.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            Dictionary with validation metrics
        """
        logger.info("Validating PDI scores...")
        
        validation_metrics = {}
        
        # Correlation with whiff rate
        if 'whiff_t1' in pairs_df.columns:
            whiff_corr = pairs_df['pdi_final'].corr(pairs_df['whiff_t1'])
            validation_metrics['whiff_correlation'] = whiff_corr
        
        # Correlation with chase rate
        if 'chase_t1' in pairs_df.columns:
            chase_corr = pairs_df['pdi_final'].corr(pairs_df['chase_t1'])
            validation_metrics['chase_correlation'] = chase_corr
        
        # Correlation with weak contact rate
        if 'weak_contact_t1' in pairs_df.columns:
            weak_corr = pairs_df['pdi_final'].corr(pairs_df['weak_contact_t1'])
            validation_metrics['weak_contact_correlation'] = weak_corr
        
        # Correlation with xwOBA (negative expected)
        if 'xwoba_t1' in pairs_df.columns:
            xwoba_corr = pairs_df['pdi_final'].corr(pairs_df['xwoba_t1'])
            validation_metrics['xwoba_correlation'] = xwoba_corr
        
        # AUC for whiff prediction
        if 'whiff_t1' in pairs_df.columns:
            try:
                auc = roc_auc_score(pairs_df['whiff_t1'], pairs_df['pdi_final'])
                validation_metrics['whiff_auc'] = auc
            except ValueError:
                validation_metrics['whiff_auc'] = 0.5
        
        logger.info("PDI validation completed")
        return validation_metrics
    
    def save_pdi_results(self, pairs_df: pd.DataFrame, pitcher_stats: pd.DataFrame, 
                        sequence_stats: pd.DataFrame, season: int):
        """Save PDI results to files."""
        
        # Save pairs with PDI scores
        pairs_path = Path(self.paths['processed']) / f"pairs_with_pdi_{season}.parquet"
        pairs_df.to_parquet(pairs_path, index=False)
        
        # Save pitcher statistics
        pitcher_path = Path(self.paths['processed']) / f"pitcher_pdi_{season}.parquet"
        pitcher_stats.to_parquet(pitcher_path, index=False)
        
        # Save sequence statistics
        sequence_path = Path(self.paths['processed']) / f"sequence_pdi_{season}.parquet"
        sequence_stats.to_parquet(sequence_path, index=False)
        
        logger.info(f"Saved PDI results for season {season}")
    
    def generate_pdi_report(self, pairs_df: pd.DataFrame, pitcher_stats: pd.DataFrame, 
                          sequence_stats: pd.DataFrame, season: int) -> str:
        """Generate a comprehensive PDI report."""
        
        report = f"""
# Pitcher Deception Index (PDI) Report - Season {season}

## Summary Statistics
- Total pitch pairs analyzed: {len(pairs_df):,}
- Pitchers with sufficient data: {len(pitcher_stats):,}
- Pitch sequences analyzed: {len(sequence_stats):,}

## Top 10 Pitchers by PDI
{pitcher_stats.head(10)[['pitcher_t', 'pdi_final_mean', 'total_pairs', 'whiff_t1_mean']].to_string(index=False)}

## Top 10 Pitch Sequences by PDI
{sequence_stats.head(10)[['pitch_sequence', 'pdi_final_mean', 'pdi_final_count', 'whiff_t1_mean']].to_string(index=False)}

## PDI Distribution
- Mean PDI: {pairs_df['pdi_final'].mean():.3f}
- Median PDI: {pairs_df['pdi_final'].median():.3f}
- Standard Deviation: {pairs_df['pdi_final'].std():.3f}
- 25th Percentile: {pairs_df['pdi_final'].quantile(0.25):.3f}
- 75th Percentile: {pairs_df['pdi_final'].quantile(0.75):.3f}

## Validation Metrics
"""
        
        # Add validation metrics
        validation_metrics = self.validate_pdi(pairs_df)
        for metric, value in validation_metrics.items():
            report += f"- {metric}: {value:.3f}\n"
        
        return report


def main():
    """CLI entry point for PDI scoring."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Calculate PDI scores")
    parser.add_argument("--season", type=int, required=True, help="Season to process")
    parser.add_argument("--config", default="config/base.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load pairs data
    pairs_path = Path("data/processed") / f"pairs_with_embeddings_{args.season}.parquet"
    if not pairs_path.exists():
        pairs_path = Path("data/processed") / f"pairs_{args.season}.parquet"
    
    pairs_df = pd.read_parquet(pairs_path)
    
    # Calculate PDI scores
    scorer = PDIScorer(args.config)
    pairs_df = scorer.calculate_hybrid_pdi(pairs_df)
    
    # Calculate statistics
    pitcher_stats = scorer.calculate_pitcher_pdi(pairs_df)
    sequence_stats = scorer.calculate_pitch_sequence_pdi(pairs_df)
    
    # Save results
    scorer.save_pdi_results(pairs_df, pitcher_stats, sequence_stats, args.season)
    
    # Generate report
    report = scorer.generate_pdi_report(pairs_df, pitcher_stats, sequence_stats, args.season)
    
    # Save report
    report_path = Path("reports/metrics") / f"pdi_report_{args.season}.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"PDI scoring completed for season {args.season}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
