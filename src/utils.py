"""
Additional utility functions for the PDI system.

This module provides helper functions for data processing, validation,
and analysis that are used across multiple components.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import yaml
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/base.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        return {}
    except yaml.YAMLError as e:
        logger.error(f"Error parsing configuration file: {e}")
        return {}


def ensure_directories(config: Dict[str, Any]):
    """Ensure all required directories exist."""
    paths = config.get('paths', {})
    for path_name, path_value in paths.items():
        Path(path_value).mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {path_value}")


def validate_data_quality(df: pd.DataFrame, required_cols: List[str]) -> Dict[str, Any]:
    """Validate data quality and return summary statistics."""
    
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'required_columns_present': all(col in df.columns for col in required_cols),
        'missing_required_cols': [col for col in required_cols if col not in df.columns]
    }
    
    # Add column-specific statistics
    for col in required_cols:
        if col in df.columns:
            quality_report[f'{col}_missing'] = df[col].isnull().sum()
            quality_report[f'{col}_missing_pct'] = (df[col].isnull().sum() / len(df)) * 100
    
    return quality_report


def calculate_correlation_matrix(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Calculate correlation matrix with target variable."""
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if target_col not in numeric_cols:
        logger.warning(f"Target column {target_col} not found in numeric columns")
        return pd.DataFrame()
    
    corr_matrix = df[numeric_cols].corr()
    target_correlations = corr_matrix[target_col].abs().sort_values(ascending=False)
    
    return pd.DataFrame({
        'feature': target_correlations.index,
        'correlation': target_correlations.values,
        'abs_correlation': target_correlations.values
    })


def create_summary_statistics(df: pd.DataFrame, group_col: str, 
                            value_cols: List[str]) -> pd.DataFrame:
    """Create summary statistics grouped by a column."""
    
    if group_col not in df.columns:
        logger.error(f"Group column {group_col} not found")
        return pd.DataFrame()
    
    available_value_cols = [col for col in value_cols if col in df.columns]
    if not available_value_cols:
        logger.error("No valid value columns found")
        return pd.DataFrame()
    
    summary_stats = df.groupby(group_col)[available_value_cols].agg([
        'count', 'mean', 'std', 'min', 'max', 'median'
    ]).round(4)
    
    # Flatten column names
    summary_stats.columns = ['_'.join(col).strip() for col in summary_stats.columns]
    summary_stats = summary_stats.reset_index()
    
    return summary_stats


def save_results_to_csv(data: pd.DataFrame, filepath: str, 
                       include_index: bool = False):
    """Save DataFrame to CSV with error handling."""
    
    try:
        data.to_csv(filepath, index=include_index)
        logger.info(f"Results saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving results to {filepath}: {e}")


def save_results_to_parquet(data: pd.DataFrame, filepath: str):
    """Save DataFrame to Parquet with error handling."""
    
    try:
        data.to_parquet(filepath, index=False)
        logger.info(f"Results saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving results to {filepath}: {e}")


def load_results_from_parquet(filepath: str) -> Optional[pd.DataFrame]:
    """Load DataFrame from Parquet with error handling."""
    
    try:
        if Path(filepath).exists():
            return pd.read_parquet(filepath)
        else:
            logger.warning(f"File not found: {filepath}")
            return None
    except Exception as e:
        logger.error(f"Error loading results from {filepath}: {e}")
        return None


def generate_timestamp() -> str:
    """Generate timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def log_data_info(df: pd.DataFrame, name: str):
    """Log basic information about a DataFrame."""
    logger.info(f"{name}: {len(df):,} rows, {len(df.columns)} columns")
    logger.info(f"{name} memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")


def check_data_availability(season: int, config: Dict[str, Any]) -> Dict[str, bool]:
    """Check availability of data files for a season."""
    
    paths = config.get('paths', {})
    processed_path = paths.get('processed', 'data/processed')
    
    files_to_check = [
        f"statcast_cleaned_{season}.parquet",
        f"pairs_{season}.parquet",
        f"pairs_with_embeddings_{season}.parquet",
        f"pairs_with_pdi_{season}.parquet",
        f"pitcher_pdi_{season}.parquet",
        f"sequence_pdi_{season}.parquet"
    ]
    
    availability = {}
    for filename in files_to_check:
        filepath = Path(processed_path) / filename
        availability[filename] = filepath.exists()
    
    return availability


def create_progress_report(season: int, config: Dict[str, Any]) -> str:
    """Create a progress report for the PDI pipeline."""
    
    availability = check_data_availability(season, config)
    
    report = f"""
# PDI Pipeline Progress Report - Season {season}

## Data Availability Status

"""
    
    for filename, exists in availability.items():
        status = "✅ Available" if exists else "❌ Missing"
        report += f"- {filename}: {status}\n"
    
    # Calculate completion percentage
    completed_steps = sum(availability.values())
    total_steps = len(availability)
    completion_pct = (completed_steps / total_steps) * 100
    
    report += f"""
## Pipeline Status
- Completed Steps: {completed_steps}/{total_steps}
- Completion Percentage: {completion_pct:.1f}%

## Next Steps
"""
    
    if not availability["statcast_cleaned_{season}.parquet"]:
        report += "- Run data ingestion: `python -m src.cli data --seasons {season}`\n"
    elif not availability["pairs_{season}.parquet"]:
        report += "- Build pitch pairs: `python -m src.cli pairs --season {season}`\n"
    elif not availability["pairs_with_embeddings_{season}.parquet"]:
        report += "- Train contrastive model: `python -m src.cli train-contrastive --season {season}`\n"
    elif not availability["pairs_with_pdi_{season}.parquet"]:
        report += "- Calculate PDI scores: `python -m src.cli score-pdi --season {season}`\n"
    elif not availability["pitcher_pdi_{season}.parquet"]:
        report += "- Link to outcomes: `python -m src.cli link-outcomes --season {season}`\n"
    else:
        report += "- Generate visualizations: `python -m src.cli leaderboards --season {season}`\n"
    
    return report


def validate_pdi_scores(pdi_scores: pd.Series) -> Dict[str, Any]:
    """Validate PDI scores and return validation metrics."""
    
    validation_metrics = {
        'count': len(pdi_scores),
        'mean': pdi_scores.mean(),
        'std': pdi_scores.std(),
        'min': pdi_scores.min(),
        'max': pdi_scores.max(),
        'median': pdi_scores.median(),
        'q25': pdi_scores.quantile(0.25),
        'q75': pdi_scores.quantile(0.75),
        'missing_count': pdi_scores.isnull().sum(),
        'missing_pct': (pdi_scores.isnull().sum() / len(pdi_scores)) * 100,
        'out_of_range': ((pdi_scores < 0) | (pdi_scores > 1)).sum(),
        'out_of_range_pct': (((pdi_scores < 0) | (pdi_scores > 1)).sum() / len(pdi_scores)) * 100
    }
    
    return validation_metrics


def create_feature_importance_plot(importance_dict: Dict[str, float], 
                                  title: str = "Feature Importance") -> str:
    """Create a simple text-based feature importance plot."""
    
    if not importance_dict:
        return "No feature importance data available."
    
    # Sort features by importance
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    plot_text = f"{title}\n" + "=" * len(title) + "\n\n"
    
    for i, (feature, importance) in enumerate(sorted_features[:10], 1):
        bar_length = int(importance * 50)  # Scale to 50 characters max
        bar = "█" * bar_length
        plot_text += f"{i:2d}. {feature:<30} {bar} {importance:.3f}\n"
    
    return plot_text


def calculate_effect_sizes(pdi_scores: pd.Series, outcomes: pd.Series) -> Dict[str, float]:
    """Calculate effect sizes between PDI tertiles and outcomes."""
    
    # Create PDI tertiles
    pdi_tertiles = pd.qcut(pdi_scores, q=3, labels=['Low', 'Medium', 'High'])
    
    effect_sizes = {}
    
    # Calculate mean outcomes by tertile
    outcome_by_tertile = outcomes.groupby(pdi_tertiles).mean()
    
    if len(outcome_by_tertile) == 3:
        # High vs Low effect size
        high_low_diff = outcome_by_tertile['High'] - outcome_by_tertile['Low']
        effect_sizes['high_vs_low'] = high_low_diff
        
        # Medium vs Low effect size
        medium_low_diff = outcome_by_tertile['Medium'] - outcome_by_tertile['Low']
        effect_sizes['medium_vs_low'] = medium_low_diff
        
        # High vs Medium effect size
        high_medium_diff = outcome_by_tertile['High'] - outcome_by_tertile['Medium']
        effect_sizes['high_vs_medium'] = high_medium_diff
    
    return effect_sizes


def format_number(value: float, decimals: int = 3) -> str:
    """Format number with specified decimal places."""
    return f"{value:.{decimals}f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format number as percentage."""
    return f"{value:.{decimals}f}%"


def create_markdown_table(data: pd.DataFrame, title: str = "") -> str:
    """Create a markdown table from DataFrame."""
    
    if data.empty:
        return f"## {title}\n\nNo data available.\n"
    
    markdown = f"## {title}\n\n" if title else ""
    
    # Create header
    markdown += "| " + " | ".join(data.columns) + " |\n"
    markdown += "| " + " | ".join(["---"] * len(data.columns)) + " |\n"
    
    # Add rows
    for _, row in data.iterrows():
        markdown += "| " + " | ".join([str(val) for val in row.values]) + " |\n"
    
    return markdown + "\n"


if __name__ == "__main__":
    # Example usage
    config = load_config()
    print("Configuration loaded successfully")
    
    # Create sample data for testing
    sample_data = pd.DataFrame({
        'pdi_score': np.random.uniform(0, 1, 100),
        'whiff_rate': np.random.uniform(0, 1, 100),
        'pitcher_id': np.random.randint(10000, 20000, 100)
    })
    
    # Test utility functions
    quality_report = validate_data_quality(sample_data, ['pdi_score', 'whiff_rate'])
    print("Quality report:", quality_report)
    
    pdi_validation = validate_pdi_scores(sample_data['pdi_score'])
    print("PDI validation:", pdi_validation)
    
    effect_sizes = calculate_effect_sizes(sample_data['pdi_score'], sample_data['whiff_rate'])
    print("Effect sizes:", effect_sizes)
