"""
Build back-to-back pitch pairs from sequential Statcast data.

This module creates consecutive pitch pairs from the same pitcher,
calculates tunnel features, and prepares data for contrastive learning.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)


class PitchPairBuilder:
    """Builds consecutive pitch pairs and calculates tunnel features."""
    
    def __init__(self, config_path: str = "config/base.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.pairs_config = self.config['pairs']
        self.paths = self.config['paths']
    
    def build_pairs(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build consecutive pitch pairs from the same pitcher.
        
        Args:
            df: Cleaned Statcast DataFrame
            
        Returns:
            DataFrame with pitch pairs (t, t+1)
        """
        logger.info("Building consecutive pitch pairs...")
        
        # Sort by game, pitcher, at-bat, pitch number
        df_sorted = df.sort_values([
            'game_pk', 'pitcher', 'at_bat_number', 'pitch_number'
        ]).reset_index(drop=True)
        
        # Create pairs where same pitcher throws consecutive pitches
        pairs = self._create_consecutive_pairs(df_sorted)
        
        # Add tunnel features
        pairs = self._add_tunnel_features(pairs)
        
        # Add outcome labels for second pitch
        pairs = self._add_outcome_labels(pairs)
        
        # Add context features
        pairs = self._add_context_features(pairs)
        
        logger.info(f"Created {len(pairs):,} pitch pairs")
        return pairs
    
    def _create_consecutive_pairs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create pairs of consecutive pitches from same pitcher."""
        
        # Identify consecutive pitches from same pitcher
        df['next_pitcher'] = df['pitcher'].shift(-1)
        df['next_game'] = df['game_pk'].shift(-1)
        df['next_at_bat'] = df['at_bat_number'].shift(-1)
        df['next_pitch_num'] = df['pitch_number'].shift(-1)
        
        # Same pitcher, same game
        same_pitcher_mask = (
            (df['pitcher'] == df['next_pitcher']) & 
            (df['game_pk'] == df['next_game'])
        )
        
        if self.pairs_config['within_pa_only']:
            # Only pairs within same at-bat
            same_pa_mask = df['at_bat_number'] == df['next_at_bat']
            pair_mask = same_pitcher_mask & same_pa_mask
        else:
            # Allow pairs across at-bats if pitcher continues
            max_gap = self.pairs_config['max_gap_pitches']
            gap_mask = (
                (df['at_bat_number'] == df['next_at_bat']) |  # Same PA
                (df['next_at_bat'] - df['at_bat_number'] <= max_gap)  # Within gap
            )
            pair_mask = same_pitcher_mask & gap_mask
        
        # Create pairs DataFrame
        pairs_df = df[pair_mask].copy()
        
        # Get next pitch data
        next_pitch_data = df.shift(-1).loc[pair_mask]
        
        # Combine current and next pitch data
        pairs_df = pd.concat([
            pairs_df.reset_index(drop=True),
            next_pitch_data.reset_index(drop=True)
        ], axis=1)
        
        # Remove debug prints and fix column naming
        # The issue is that we have duplicate column names, so we need to handle this properly
        
        # Get the number of columns from the original dataframe
        n_cols = len(df.columns)
        
        # Split the combined dataframe
        current_pitch_data = pairs_df.iloc[:, :n_cols].copy()
        next_pitch_data_clean = pairs_df.iloc[:, n_cols:].copy()
        
        # Rename columns with suffixes
        current_pitch_data.columns = [f"{col}_t" for col in current_pitch_data.columns]
        next_pitch_data_clean.columns = [f"{col}_t1" for col in next_pitch_data_clean.columns]
        
        # Combine with proper naming
        pairs_df = pd.concat([current_pitch_data, next_pitch_data_clean], axis=1)
        
        # Remove intentional walks if configured
        if not self.pairs_config['include_intentional_walks']:
            # Check if description columns exist before filtering
            if 'description_t' in pairs_df.columns and 'description_t1' in pairs_df.columns:
                pairs_df = pairs_df[
                    ~((pairs_df['description_t'] == 'intent_ball') |
                      (pairs_df['description_t1'] == 'intent_ball'))
                ]
        
        return pairs_df
    
    def _add_tunnel_features(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate early similarity and late divergence features."""
        
        logger.info("Calculating tunnel features...")
        
        # Early similarity features
        pairs_df['release_distance'] = np.sqrt(
            (pairs_df['release_pos_x_t'] - pairs_df['release_pos_x_t1'])**2 +
            (pairs_df['release_pos_y_t'] - pairs_df['release_pos_y_t1'])**2 +
            (pairs_df['release_pos_z_t'] - pairs_df['release_pos_z_t1'])**2
        )
        
        # Initial velocity cosine similarity
        v1 = np.array([
            pairs_df['vx0_t'], pairs_df['vy0_t'], pairs_df['vz0_t']
        ]).T
        v2 = np.array([
            pairs_df['vx0_t1'], pairs_df['vy0_t1'], pairs_df['vz0_t1']
        ]).T
        
        # Calculate cosine similarity
        dot_product = np.sum(v1 * v2, axis=1)
        norm_v1 = np.linalg.norm(v1, axis=1)
        norm_v2 = np.linalg.norm(v2, axis=1)
        
        pairs_df['initial_velocity_cosine'] = dot_product / (norm_v1 * norm_v2 + 1e-8)
        
        # Early trajectory similarity (approximate)
        pairs_df['early_trajectory_similarity'] = (
            pairs_df['initial_velocity_cosine'] * 
            np.exp(-pairs_df['release_distance'] / 0.5)  # Decay with distance
        )
        
        # Late divergence features
        pairs_df['plate_location_distance'] = np.sqrt(
            (pairs_df['plate_x_t'] - pairs_df['plate_x_t1'])**2 +
            (pairs_df['plate_z_t'] - pairs_df['plate_z_t1'])**2
        )
        
        pairs_df['movement_distance'] = np.sqrt(
            (pairs_df['pfx_x_t'] - pairs_df['pfx_x_t1'])**2 +
            (pairs_df['pfx_z_t'] - pairs_df['pfx_z_t1'])**2
        )
        
        pairs_df['speed_difference'] = np.abs(
            pairs_df['release_speed_t'] - pairs_df['release_speed_t1']
        )
        
        # Pitch type changes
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
        
        # Classic tunnel score (for baseline)
        pairs_df['tunnel_score'] = (
            -pairs_df['release_distance'] + 
            pairs_df['movement_distance'] + 
            pairs_df['plate_location_distance']
        )
        
        # Normalize tunnel score
        pairs_df['tunnel_score_z'] = (
            (pairs_df['tunnel_score'] - pairs_df['tunnel_score'].mean()) / 
            pairs_df['tunnel_score'].std()
        )
        
        return pairs_df
    
    def _add_outcome_labels(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Add outcome labels for the second pitch in each pair."""
        
        # Create whiff labels from description
        if 'description_t1' in pairs_df.columns:
            whiff_descriptions = ['swinging_strike', 'swinging_strike_blocked', 'missed_bunt']
            pairs_df['whiff_t1'] = pairs_df['description_t1'].isin(whiff_descriptions)
        else:
            pairs_df['whiff_t1'] = False
        
        # Create chase labels (swing at ball)
        if 'description_t1' in pairs_df.columns and 'zone_t1' in pairs_df.columns:
            chase_descriptions = ['swinging_strike', 'swinging_strike_blocked', 'foul']
            pairs_df['chase_t1'] = (
                pairs_df['description_t1'].isin(chase_descriptions) & 
                (pairs_df['zone_t1'] < 1) | (pairs_df['zone_t1'] > 9)
            )
        else:
            pairs_df['chase_t1'] = False
        
        # Create weak contact labels
        if 'launch_speed_t1' in pairs_df.columns and 'launch_angle_t1' in pairs_df.columns:
            pairs_df['weak_contact_t1'] = (
                (pairs_df['launch_speed_t1'] < 85) & 
                (pairs_df['launch_angle_t1'] < 10) &
                (pairs_df['launch_speed_t1'] > 0)  # Valid contact
            )
        else:
            pairs_df['weak_contact_t1'] = False
        
        # Expected wOBA on second pitch (if available)
        if 'estimated_woba_using_speedangle_t1' in pairs_df.columns:
            pairs_df['xwoba_t1'] = pairs_df['estimated_woba_using_speedangle_t1'].fillna(0.32)
        else:
            pairs_df['xwoba_t1'] = 0.32  # League average
        
        # Run value (approximate from xwOBA)
        pairs_df['rv100_t1'] = (pairs_df['xwoba_t1'] - 0.32) * 100
        
        return pairs_df
    
    def _add_context_features(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Add contextual features for pair analysis."""
        
        # Count context
        pairs_df['count_t'] = pairs_df['balls_t'].astype(str) + '-' + pairs_df['strikes_t'].astype(str)
        pairs_df['count_t1'] = pairs_df['balls_t1'].astype(str) + '-' + pairs_df['strikes_t1'].astype(str)
        
        # Base/out state (if available)
        if 'bases_occupied_t' in pairs_df.columns:
            pairs_df['bases_occupied_t'] = pairs_df['bases_occupied_t']
        else:
            pairs_df['bases_occupied_t'] = 0
            
        if 'outs_t' in pairs_df.columns:
            pairs_df['outs_t'] = pairs_df['outs_t']
        else:
            pairs_df['outs_t'] = 0
        
        # Platoon advantage (if available)
        if 'platoon_advantage_t' in pairs_df.columns:
            pairs_df['platoon_advantage_t'] = pairs_df['platoon_advantage_t']
        else:
            pairs_df['platoon_advantage_t'] = False
        
        # Game context (if available)
        if 'late_inning_t' in pairs_df.columns:
            pairs_df['late_inning_t'] = pairs_df['late_inning_t']
        else:
            pairs_df['late_inning_t'] = False
            
        if 'score_diff_t' in pairs_df.columns:
            pairs_df['score_diff_t'] = pairs_df['score_diff_t']
        else:
            pairs_df['score_diff_t'] = 0
        
        # Pitch sequence position (if available)
        if 'pitch_in_ab_t' in pairs_df.columns:
            pairs_df['pitch_in_ab_t'] = pairs_df['pitch_in_ab_t']
        else:
            pairs_df['pitch_in_ab_t'] = pairs_df['pitch_number_t']
            
        if 'pitch_in_ab_t1' in pairs_df.columns:
            pairs_df['pitch_in_ab_t1'] = pairs_df['pitch_in_ab_t1']
        else:
            pairs_df['pitch_in_ab_t1'] = pairs_df['pitch_number_t1']
        
        return pairs_df
    
    def filter_pairs(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Filter pairs based on quality and minimum thresholds."""
        
        initial_len = len(pairs_df)
        
        # Remove pairs with missing key features
        required_cols = [
            'release_distance', 'initial_velocity_cosine', 'plate_location_distance',
            'movement_distance', 'whiff_t1', 'chase_t1'
        ]
        
        pairs_df = pairs_df.dropna(subset=required_cols)
        
        # Remove extreme outliers
        pairs_df = pairs_df[
            (pairs_df['release_distance'] <= 2.0) &  # Reasonable release distance
            (pairs_df['plate_location_distance'] <= 3.0) &  # Reasonable plate distance
            (pairs_df['speed_difference'] <= 20)  # Reasonable speed difference
        ]
        
        # Remove pairs with identical pitches (no deception possible)
        identical_mask = (
            (pairs_df['pitch_type_t'] == pairs_df['pitch_type_t1']) &
            (pairs_df['plate_location_distance'] < 0.1) &
            (pairs_df['movement_distance'] < 0.1)
        )
        pairs_df = pairs_df[~identical_mask]
        
        logger.info(f"Filtered pairs: {initial_len:,} -> {len(pairs_df):,}")
        
        return pairs_df
    
    def aggregate_pitcher_stats(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate pair statistics by pitcher."""
        
        logger.info("Aggregating pitcher statistics...")
        
        pitcher_stats = pairs_df.groupby('pitcher_t').agg({
            'release_distance': ['mean', 'std'],
            'initial_velocity_cosine': ['mean', 'std'],
            'plate_location_distance': ['mean', 'std'],
            'movement_distance': ['mean', 'std'],
            'tunnel_score_z': ['mean', 'std'],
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
        
        logger.info(f"Aggregated stats for {len(pitcher_stats)} pitchers")
        
        return pitcher_stats
    
    def save_pairs(self, pairs_df: pd.DataFrame, season: int):
        """Save pairs data to parquet file."""
        # Remove duplicate columns
        pairs_df = pairs_df.loc[:, ~pairs_df.columns.duplicated()]
        
        output_path = Path(self.paths['processed']) / f"pairs_{season}.parquet"
        pairs_df.to_parquet(output_path, index=False)
        logger.info(f"Saved {len(pairs_df):,} pairs to {output_path}")
        
        # Also save pitcher aggregates
        pitcher_stats = self.aggregate_pitcher_stats(pairs_df)
        pitcher_path = Path(self.paths['processed']) / f"pitcher_stats_{season}.parquet"
        pitcher_stats.to_parquet(pitcher_path, index=False)
        logger.info(f"Saved pitcher stats to {pitcher_path}")


def main():
    """CLI entry point for building pitch pairs."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build pitch pairs from Statcast data")
    parser.add_argument("--season", type=int, required=True, help="Season to process")
    parser.add_argument("--config", default="config/base.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load cleaned data
    from src.data.io_statcast import StatcastIngester
    ingester = StatcastIngester(args.config)
    df = ingester.load_season_data(args.season)
    
    if df is None:
        logger.error(f"No data found for season {args.season}")
        return
    
    # Build pairs
    builder = PitchPairBuilder(args.config)
    pairs_df = builder.build_pairs(df)
    pairs_df = builder.filter_pairs(pairs_df)
    
    # Save results
    builder.save_pairs(pairs_df, args.season)
    
    print(f"Successfully created {len(pairs_df):,} pitch pairs for {args.season}")


if __name__ == "__main__":
    main()
