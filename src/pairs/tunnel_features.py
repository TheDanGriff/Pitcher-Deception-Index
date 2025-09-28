"""
Advanced tunnel feature engineering for pitch pairs.

This module provides sophisticated feature engineering for measuring
early similarity and late divergence in pitch sequences.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy.spatial.distance import cosine
from scipy.stats import zscore

logger = logging.getLogger(__name__)


class TunnelFeatureEngineer:
    """Advanced feature engineering for pitch tunneling analysis."""
    
    def __init__(self):
        self.feature_names = []
    
    def calculate_early_similarity_features(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate comprehensive early similarity features.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            
        Returns:
            DataFrame with additional early similarity features
        """
        logger.info("Calculating early similarity features...")
        
        # Release point metrics
        pairs_df['release_distance_3d'] = np.sqrt(
            (pairs_df['release_pos_x_t'] - pairs_df['release_pos_x_t1'])**2 +
            (pairs_df['release_pos_y_t'] - pairs_df['release_pos_y_t1'])**2 +
            (pairs_df['release_pos_z_t'] - pairs_df['release_pos_z_t1'])**2
        )
        
        pairs_df['release_distance_2d'] = np.sqrt(
            (pairs_df['release_pos_x_t'] - pairs_df['release_pos_x_t1'])**2 +
            (pairs_df['release_pos_z_t'] - pairs_df['release_pos_z_t1'])**2
        )
        
        pairs_df['release_height_diff'] = np.abs(
            pairs_df['release_pos_z_t'] - pairs_df['release_pos_z_t1']
        )
        
        pairs_df['release_side_diff'] = np.abs(
            pairs_df['release_pos_x_t'] - pairs_df['release_pos_x_t1']
        )
        
        # Initial velocity analysis
        v1 = np.array([
            pairs_df['vx0_t'], pairs_df['vy0_t'], pairs_df['vz0_t']
        ]).T
        
        v2 = np.array([
            pairs_df['vx0_t1'], pairs_df['vy0_t1'], pairs_df['vz0_t1']
        ]).T
        
        # Cosine similarity
        dot_product = np.sum(v1 * v2, axis=1)
        norm_v1 = np.linalg.norm(v1, axis=1)
        norm_v2 = np.linalg.norm(v2, axis=1)
        
        pairs_df['velocity_cosine_similarity'] = dot_product / (norm_v1 * norm_v2 + 1e-8)
        
        # Velocity magnitude difference
        pairs_df['velocity_magnitude_diff'] = np.abs(
            np.linalg.norm(v1, axis=1) - np.linalg.norm(v2, axis=1)
        )
        
        # Velocity angle difference (in degrees)
        angle_diff = np.arccos(np.clip(pairs_df['velocity_cosine_similarity'], -1, 1))
        pairs_df['velocity_angle_diff'] = np.degrees(angle_diff)
        
        # Early trajectory similarity (weighted by release distance)
        pairs_df['early_trajectory_similarity'] = (
            pairs_df['velocity_cosine_similarity'] * 
            np.exp(-pairs_df['release_distance_3d'] / 0.3)
        )
        
        # Spin axis similarity (if available)
        if 'release_spin_rate_t' in pairs_df.columns and 'release_spin_rate_t1' in pairs_df.columns:
            pairs_df['spin_rate_diff'] = np.abs(
                pairs_df['release_spin_rate_t'] - pairs_df['release_spin_rate_t1']
            )
            
            # Normalized spin rate difference
            avg_spin = (pairs_df['release_spin_rate_t'] + pairs_df['release_spin_rate_t1']) / 2
            pairs_df['spin_rate_diff_normalized'] = pairs_df['spin_rate_diff'] / (avg_spin + 1e-8)
        
        return pairs_df
    
    def calculate_late_divergence_features(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate comprehensive late divergence features.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            
        Returns:
            DataFrame with additional late divergence features
        """
        logger.info("Calculating late divergence features...")
        
        # Plate location divergence
        pairs_df['plate_location_distance'] = np.sqrt(
            (pairs_df['plate_x_t'] - pairs_df['plate_x_t1'])**2 +
            (pairs_df['plate_z_t'] - pairs_df['plate_z_t1'])**2
        )
        
        pairs_df['plate_x_diff'] = np.abs(
            pairs_df['plate_x_t'] - pairs_df['plate_x_t1']
        )
        
        pairs_df['plate_z_diff'] = np.abs(
            pairs_df['plate_z_t'] - pairs_df['plate_z_t1']
        )
        
        # Movement divergence
        pairs_df['movement_distance'] = np.sqrt(
            (pairs_df['pfx_x_t'] - pairs_df['pfx_x_t1'])**2 +
            (pairs_df['pfx_z_t'] - pairs_df['pfx_z_t1'])**2
        )
        
        pairs_df['horizontal_movement_diff'] = np.abs(
            pairs_df['pfx_x_t'] - pairs_df['pfx_x_t1']
        )
        
        pairs_df['vertical_movement_diff'] = np.abs(
            pairs_df['pfx_z_t'] - pairs_df['pfx_z_t1']
        )
        
        # Speed divergence
        pairs_df['speed_difference'] = np.abs(
            pairs_df['release_speed_t'] - pairs_df['release_speed_t1']
        )
        
        pairs_df['speed_difference_normalized'] = (
            pairs_df['speed_difference'] / 
            ((pairs_df['release_speed_t'] + pairs_df['release_speed_t1']) / 2 + 1e-8)
        )
        
        # Pitch type divergence
        pairs_df['pitch_type_change'] = (
            pairs_df['pitch_type_t'] != pairs_df['pitch_type_t1']
        )
        
        # Pitch group changes (if available)
        if 'pitch_group_t' in pairs_df.columns and 'pitch_group_t1' in pairs_df.columns:
            pairs_df['pitch_group_change'] = (
                pairs_df['pitch_group_t'] != pairs_df['pitch_group_t1']
            )
        else:
            pairs_df['pitch_group_change'] = False
        
        # Zone divergence
        pairs_df['zone_change'] = (
            pairs_df['zone_t'] != pairs_df['zone_t1']
        )
        
        # Strike zone indicators (if available)
        if 'in_strike_zone_t' in pairs_df.columns and 'in_strike_zone_t1' in pairs_df.columns:
            pairs_df['in_zone_t'] = pairs_df['in_strike_zone_t']
            pairs_df['in_zone_t1'] = pairs_df['in_strike_zone_t1']
        else:
            # Approximate strike zone using plate coordinates
            pairs_df['in_zone_t'] = (
                (pairs_df['plate_x_t'].abs() <= 0.83) & 
                (pairs_df['plate_z_t'] >= pairs_df['sz_bot_t']) & 
                (pairs_df['plate_z_t'] <= pairs_df['sz_top_t'])
            )
            pairs_df['in_zone_t1'] = (
                (pairs_df['plate_x_t1'].abs() <= 0.83) & 
                (pairs_df['plate_z_t1'] >= pairs_df['sz_bot_t1']) & 
                (pairs_df['plate_z_t1'] <= pairs_df['sz_top_t1'])
            )
        
        pairs_df['zone_status_change'] = (
            pairs_df['in_zone_t'] != pairs_df['in_zone_t1']
        )
        
        return pairs_df
    
    def calculate_advanced_tunnel_metrics(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate advanced tunnel metrics combining early and late features.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            
        Returns:
            DataFrame with advanced tunnel metrics
        """
        logger.info("Calculating advanced tunnel metrics...")
        
        # Weighted tunnel score
        alpha_early = 0.6
        beta_late = 0.4
        
        # Normalize early similarity (higher = more similar)
        early_sim_norm = (pairs_df['velocity_cosine_similarity'] + 1) / 2  # [-1,1] -> [0,1]
        early_sim_norm *= np.exp(-pairs_df['release_distance_3d'] / 0.5)  # Weight by distance
        
        # Normalize late divergence (higher = more different)
        late_div_norm = (
            pairs_df['plate_location_distance'] / 3.0 +  # Normalize by max reasonable distance
            pairs_df['movement_distance'] / 2.0 +        # Normalize by max reasonable movement
            pairs_df['speed_difference_normalized']      # Already normalized
        ) / 3.0
        
        # Clip to [0,1]
        late_div_norm = np.clip(late_div_norm, 0, 1)
        
        # Combined tunnel score
        pairs_df['tunnel_score_advanced'] = (
            alpha_early * early_sim_norm + 
            beta_late * late_div_norm
        )
        
        # Deception potential (high early similarity + high late divergence)
        pairs_df['deception_potential'] = (
            early_sim_norm * late_div_norm
        )
        
        # Tunnel consistency (low variance in early features)
        pairs_df['tunnel_consistency'] = 1 / (1 + pairs_df['release_distance_3d'])
        
        # Late surprise (unexpected movement/location given early cues)
        expected_movement = pairs_df['movement_distance'].mean()
        pairs_df['late_surprise'] = (
            pairs_df['movement_distance'] / expected_movement
        )
        
        # Count-weighted tunnel score
        count_weights = {
            '0-0': 1.0,
            'Early': 1.2,
            'Late': 1.5,
            'Two Strike': 2.0
        }
        
        # Count-based weights (if available)
        if 'count_type_t' in pairs_df.columns:
            pairs_df['count_weight'] = pairs_df['count_type_t'].map(count_weights).fillna(1.0)
        else:
            pairs_df['count_weight'] = 1.0
        pairs_df['tunnel_score_weighted'] = (
            pairs_df['tunnel_score_advanced'] * pairs_df['count_weight']
        )
        
        return pairs_df
    
    def calculate_pitch_sequence_features(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate features related to pitch sequence context.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            
        Returns:
            DataFrame with sequence context features
        """
        logger.info("Calculating pitch sequence features...")
        
        # Sequence position features
        pairs_df['pitch_1_of_sequence'] = pairs_df['pitch_in_ab_t'] == 1
        pairs_df['pitch_2_of_sequence'] = pairs_df['pitch_in_ab_t'] == 2
        pairs_df['late_in_sequence'] = pairs_df['pitch_in_ab_t'] >= 4
        
        # Count progression
        pairs_df['count_progression'] = (
            pairs_df['balls_t1'] - pairs_df['balls_t'] + 
            pairs_df['strikes_t1'] - pairs_df['strikes_t']
        )
        
        # Pressure situations
        # Pressure situations (if available)
        if 'late_inning_t' in pairs_df.columns and 'bases_occupied_t' in pairs_df.columns:
            pairs_df['high_pressure'] = (
                (pairs_df['balls_t'] >= 3) |  # Full count
                (pairs_df['strikes_t'] >= 2) |  # Two strikes
                (pairs_df['late_inning_t']) |  # Late inning
                (pairs_df['bases_occupied_t'] >= 2)  # Runners in scoring position
            )
        else:
            pairs_df['high_pressure'] = (
                (pairs_df['balls_t'] >= 3) |  # Full count
                (pairs_df['strikes_t'] >= 2)   # Two strikes
            )
        
        # Platoon advantage context
        # Platoon advantage (if available)
        if 'platoon_advantage_t' in pairs_df.columns and 'platoon_advantage_t1' in pairs_df.columns:
            pairs_df['platoon_advantage_t'] = pairs_df['platoon_advantage_t']
            pairs_df['platoon_advantage_t1'] = pairs_df['platoon_advantage_t1']
        else:
            pairs_df['platoon_advantage_t'] = False
            pairs_df['platoon_advantage_t1'] = False
        
        # Game state context (if available)
        if 'score_diff_t' in pairs_df.columns:
            pairs_df['close_game'] = np.abs(pairs_df['score_diff_t']) <= 2
            pairs_df['blowout_game'] = np.abs(pairs_df['score_diff_t']) >= 5
        else:
            pairs_df['close_game'] = False
            pairs_df['blowout_game'] = False
        
        return pairs_df
    
    def create_feature_matrix(self, pairs_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Create feature matrix for machine learning models.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        logger.info("Creating feature matrix...")
        
        # Apply all feature engineering steps
        pairs_df = self.calculate_early_similarity_features(pairs_df)
        pairs_df = self.calculate_late_divergence_features(pairs_df)
        pairs_df = self.calculate_advanced_tunnel_metrics(pairs_df)
        pairs_df = self.calculate_pitch_sequence_features(pairs_df)
        
        # Select features for ML models
        feature_cols = [
            # Early similarity features
            'release_distance_3d', 'release_distance_2d', 'release_height_diff', 'release_side_diff',
            'velocity_cosine_similarity', 'velocity_magnitude_diff', 'velocity_angle_diff',
            'early_trajectory_similarity',
            
            # Late divergence features
            'plate_location_distance', 'plate_x_diff', 'plate_z_diff',
            'movement_distance', 'horizontal_movement_diff', 'vertical_movement_diff',
            'speed_difference', 'speed_difference_normalized',
            
            # Advanced tunnel metrics
            'tunnel_score_advanced', 'deception_potential', 'tunnel_consistency',
            'late_surprise', 'tunnel_score_weighted',
            
            # Sequence context
            'pitch_1_of_sequence', 'pitch_2_of_sequence', 'late_in_sequence',
            'count_progression', 'high_pressure', 'platoon_advantage_t',
            'close_game', 'blowout_game'
        ]
        
        # Add spin features if available
        if 'spin_rate_diff' in pairs_df.columns:
            feature_cols.extend(['spin_rate_diff', 'spin_rate_diff_normalized'])
        
        # Create feature matrix
        feature_matrix = pairs_df[feature_cols].copy()
        
        # Handle missing values
        feature_matrix = feature_matrix.fillna(feature_matrix.median())
        
        # Store feature names
        self.feature_names = feature_cols
        
        logger.info(f"Created feature matrix with {len(feature_cols)} features")
        
        return feature_matrix, self.feature_names
    
    def calculate_feature_importance(self, pairs_df: pd.DataFrame, 
                                   target_col: str = 'whiff_t1') -> pd.DataFrame:
        """
        Calculate feature importance using correlation analysis.
        
        Args:
            pairs_df: DataFrame with pitch pairs
            target_col: Target variable for importance calculation
            
        Returns:
            DataFrame with feature importance scores
        """
        logger.info(f"Calculating feature importance for {target_col}...")
        
        # Create feature matrix
        feature_matrix, feature_names = self.create_feature_matrix(pairs_df)
        
        # Calculate correlations with target
        correlations = feature_matrix.corrwith(pairs_df[target_col]).abs().sort_values(ascending=False)
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'feature': correlations.index,
            'correlation': correlations.values,
            'abs_correlation': correlations.values
        })
        
        return importance_df


def main():
    """CLI entry point for tunnel feature engineering."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Engineer tunnel features for pitch pairs")
    parser.add_argument("--input", required=True, help="Input pairs parquet file")
    parser.add_argument("--output", required=True, help="Output features parquet file")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load pairs data
    pairs_df = pd.read_parquet(args.input)
    
    # Engineer features
    engineer = TunnelFeatureEngineer()
    feature_matrix, feature_names = engineer.create_feature_matrix(pairs_df)
    
    # Combine with original data
    result_df = pd.concat([pairs_df, feature_matrix], axis=1)
    
    # Save results
    result_df.to_parquet(args.output, index=False)
    
    print(f"Engineered {len(feature_names)} features for {len(result_df):,} pitch pairs")
    print(f"Features: {', '.join(feature_names[:10])}...")


if __name__ == "__main__":
    main()
