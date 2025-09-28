"""
Command-line interface for the Pitcher Deception Index system.

This module provides a comprehensive CLI for running the entire PDI pipeline
from data ingestion to visualization generation.
"""

import click
import logging
import yaml
from pathlib import Path
from typing import List, Optional
import pandas as pd
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.text import Text

# Import our modules
from src.data.io_statcast import StatcastIngester
from src.data.cleaning import StatcastCleaner
from src.pairs.build_pairs import PitchPairBuilder
from src.pairs.tunnel_features import TunnelFeatureEngineer
from src.modeling.deception_score import PDIScorer
# Defer heavy viz imports to command-time to avoid env issues during non-viz commands
try:
	from src.viz.tunnel_maps import TunnelVisualizer, LeaderboardVisualizer  # may import heavy deps
except Exception:
	TunnelVisualizer = None
	LeaderboardVisualizer = None

# Disable emojis to avoid Windows cp1252 encoding errors in some terminals
console = Console(emoji=False)


def setup_logging(level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('pdi.log')
        ]
    )


@click.group()
@click.option('--config', default='config/base.yaml', help='Path to config file')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, config, verbose):
    """Pitcher Deception Index (PDI) Analysis System"""
    ctx.ensure_object(dict)
    ctx.obj['config'] = config
    ctx.obj['verbose'] = verbose
    
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(log_level)
    
    # Load config
    with open(config, 'r') as f:
        ctx.obj['config_data'] = yaml.safe_load(f)


@cli.command()
@click.option('--seasons', multiple=True, type=int, required=True, help='Seasons to download')
@click.pass_context
def data(ctx, seasons):
    """Download and clean Statcast data for specified seasons."""
    
    console.print(Panel.fit("📊 Downloading Statcast Data", style="bold blue"))
    
    seasons_list = list(seasons)
    console.print(f"Downloading data for seasons: {seasons_list}")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Downloading data...", total=None)
        
        # Download data
        ingester = StatcastIngester(ctx.obj['config'])
        season_data = ingester.download_season_data(seasons_list)
        
        progress.update(task, description="Cleaning data...")
        
        # Clean data
        cleaner = StatcastCleaner()
        for season, df in season_data.items():
            cleaned_df, quality_report = cleaner.clean_full_dataset(df)
            
            # Save cleaned data
            cleaned_path = Path(ctx.obj['config_data']['paths']['interim']) / f"statcast_cleaned_{season}.parquet"
            cleaned_df.to_parquet(cleaned_path, index=False)
            
            console.print(f"✅ Season {season}: {len(cleaned_df):,} pitches processed")
    
    console.print("🎉 Data download and cleaning completed!")


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def pairs(ctx, season):
    """Build pitch pairs and calculate tunnel features."""
    
    console.print(Panel.fit(f"🔗 Building Pitch Pairs - Season {season}", style="bold green"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Loading data...", total=None)
        
        # Load cleaned data
        ingester = StatcastIngester(ctx.obj['config'])
        df = ingester.load_season_data(season)
        
        if df is None:
            console.print(f"❌ No data found for season {season}")
            return
        
        progress.update(task, description="Building pairs...")
        
        # Build pairs
        builder = PitchPairBuilder(ctx.obj['config'])
        pairs_df = builder.build_pairs(df)
        pairs_df = builder.filter_pairs(pairs_df)
        
        progress.update(task, description="Engineering features...")
        
        # Engineer tunnel features
        engineer = TunnelFeatureEngineer()
        feature_matrix, feature_names = engineer.create_feature_matrix(pairs_df)
        
        # Combine with original data
        result_df = pd.concat([pairs_df, feature_matrix], axis=1)
        
        progress.update(task, description="Saving results...")
        
        # Save results
        builder.save_pairs(result_df, season)
        
        console.print(f"✅ Created {len(result_df):,} pitch pairs with {len(feature_names)} features")
    
    console.print("🎉 Pitch pairs and features completed!")


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def train_contrastive(ctx, season):
    """Train contrastive learning model for pitch embeddings."""
    
    console.print(Panel.fit(f"🧠 Training Contrastive Model - Season {season}", style="bold purple"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Loading pairs data...", total=None)
        
        # Load pairs data
        pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_{season}.parquet"
        pairs_df = pd.read_parquet(pairs_path)
        
        progress.update(task, description="Training model...")
        
        # Train contrastive model (lazy import to avoid heavy deps on non-training commands)
        from src.modeling.contrastive import ContrastiveTrainer
        trainer = ContrastiveTrainer(ctx.obj['config'])
        model = trainer.train_model(pairs_df)
        
        progress.update(task, description="Generating embeddings...")
        
        # Generate embeddings
        similarities = trainer.generate_embeddings(model, pairs_df)
        
        # Save results
        pairs_df['learned_similarity'] = similarities
        output_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_with_embeddings_{season}.parquet"
        pairs_df.to_parquet(output_path, index=False)
        
        console.print(f"✅ Generated embeddings for {len(pairs_df):,} pitch pairs")
    
    console.print("🎉 Contrastive learning completed!")


@cli.command()
@click.pass_context
def train_contrastive_multi(ctx):
    """Train contrastive model on multiple seasons listed in config (concatenated)."""
    seasons = ctx.obj['config_data'].get('seasons', [])
    if not seasons:
        console.print("❌ No seasons found in config. Add 'seasons: [2019, ... , 2024]' to config/base.yaml")
        return

    console.print(Panel.fit(f"🧠 Training Contrastive Model - Multi-season {seasons}", style="bold purple"))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Loading pairs data...", total=None)

        # Concatenate pairs across seasons
        dfs = []
        for y in seasons:
            p = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_{y}.parquet"
            if p.exists():
                dfs.append(pd.read_parquet(p))
            else:
                console.print(f"⚠️ Pairs not found for {y} at {p}; run 'pairs --season {y}' first.")

        if not dfs:
            console.print("❌ No pairs files found. Aborting.")
            return

        pairs_df = pd.concat(dfs, ignore_index=True)

        progress.update(task, description="Training model...")

        # Train contrastive model (lazy import)
        from src.modeling.contrastive import ContrastiveTrainer
        trainer = ContrastiveTrainer(ctx.obj['config'])
        model = trainer.train_model(pairs_df)

        console.print("✅ Multi-season training completed and best model saved.")

@cli.command()
@click.option('--extra-epochs', type=int, default=3, help='Additional epochs to continue training')
@click.pass_context
def continue_contrastive(ctx, extra_epochs):
    """Continue training the contrastive model from the last checkpoint."""
    from src.modeling.contrastive import ContrastiveTrainer
    
    console.print(Panel.fit(f"Continue Training Contrastive Model (+{extra_epochs} epochs)", style="bold purple"))
    
    seasons = ctx.obj['config_data'].get('seasons', [2024])
    latest_season = max(seasons)
    pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_{latest_season}.parquet"
    if not pairs_path.exists():
        console.print(f"Pairs data not found: {pairs_path}", style="red")
        return
    
    pairs_df = pd.read_parquet(pairs_path)
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Continuing training...", total=None)
        trainer = ContrastiveTrainer(ctx.obj['config'])
        trainer.contrastive_config['epochs'] = max(trainer.contrastive_config.get('epochs', 15), extra_epochs)
        model = trainer.continue_training(pairs_df, extra_epochs=extra_epochs)
        progress.update(task, description="Evaluating model...")
        metrics = trainer.evaluate_model(model, pairs_df)
    
    console.print("\nModel Evaluation Results (after continue):", style="bold green")
    console.print(f"  ROC-AUC: {metrics['auc_roc']:.4f} | PR-AUC: {metrics['auc_pr']:.4f} | R^2: {metrics['r2']:.4f}")
    console.print(f"  Recall@1: {metrics['recall_at_1']:.4f} | Recall@5: {metrics['recall_at_5']:.4f} | MAP: {metrics['map']:.4f}")
    console.print("Continue training completed and metrics saved.")

@cli.command()
@click.pass_context
def evaluate_model(ctx):
    """Evaluate trained contrastive model with comprehensive metrics."""
    
    console.print(Panel.fit("📊 Evaluating Contrastive Model", style="bold blue"))
    
    # Load pairs data (use latest season or multi-season data)
    seasons = ctx.obj['config_data'].get('seasons', [2024])
    latest_season = max(seasons)
    
    pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_{latest_season}.parquet"
    if not pairs_path.exists():
        console.print(f"❌ Pairs data not found: {pairs_path}", style="red")
        return
    
    pairs_df = pd.read_parquet(pairs_path)
    console.print(f"📊 Loaded {len(pairs_df):,} pitch pairs", style="green")
    
    # Load trained model and evaluate
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Evaluating model...", total=None)
        
        from src.modeling.contrastive import ContrastiveTrainer
        trainer = ContrastiveTrainer(ctx.obj['config'])
        model = trainer._load_model()
        metrics = trainer.evaluate_model(model, pairs_df)
    
    # Display results
    console.print("\n🎯 Model Evaluation Results:", style="bold green")
    console.print("=" * 50)
    
    # Classification metrics
    console.print("\n📈 Classification Metrics:", style="bold")
    console.print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    console.print(f"  Precision: {metrics['precision']:.4f}")
    console.print(f"  Recall:    {metrics['recall']:.4f}")
    console.print(f"  F1-Score:  {metrics['f1']:.4f}")
    
    # AUC metrics
    console.print("\n🎯 AUC Metrics:", style="bold")
    console.print(f"  ROC-AUC:   {metrics['auc_roc']:.4f}")
    console.print(f"  PR-AUC:    {metrics['auc_pr']:.4f}")
    
    # Retrieval metrics
    console.print("\n🔍 Retrieval Metrics:", style="bold")
    console.print(f"  Recall@1:  {metrics['recall_at_1']:.4f}")
    console.print(f"  Recall@5:  {metrics['recall_at_5']:.4f}")
    console.print(f"  Recall@10: {metrics['recall_at_10']:.4f}")
    console.print(f"  MAP:       {metrics['map']:.4f}")
    
    # Regression metric
    console.print("\n📊 Regression Metric:", style="bold")
    console.print(f"  R²:        {metrics['r2']:.4f}")
    
    console.print("\n✅ Model evaluation completed.", style="green")

@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def score_pdi(ctx, season):
    """Calculate PDI scores for all pitch pairs."""
    
    console.print(Panel.fit(f"📈 Calculating PDI Scores - Season {season}", style="bold yellow"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Loading data...", total=None)
        
        # Load pairs data
        pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_with_embeddings_{season}.parquet"
        if not pairs_path.exists():
            pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_{season}.parquet"
        
        pairs_df = pd.read_parquet(pairs_path)
        
        progress.update(task, description="Calculating PDI scores...")
        
        # Calculate PDI scores
        scorer = PDIScorer(ctx.obj['config'])
        pairs_df = scorer.calculate_hybrid_pdi(pairs_df)
        
        progress.update(task, description="Calculating statistics...")
        
        # Calculate statistics
        pitcher_stats = scorer.calculate_pitcher_pdi(pairs_df)
        sequence_stats = scorer.calculate_pitch_sequence_pdi(pairs_df)
        
        progress.update(task, description="Saving results...")
        
        # Save results
        scorer.save_pdi_results(pairs_df, pitcher_stats, sequence_stats, season)
        
        # Generate report
        report = scorer.generate_pdi_report(pairs_df, pitcher_stats, sequence_stats, season)
        report_path = Path(ctx.obj['config_data']['paths']['reports']) / "metrics" / f"pdi_report_{season}.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        console.print(f"✅ Calculated PDI for {len(pairs_df):,} pitch pairs")
        console.print(f"📊 Generated statistics for {len(pitcher_stats)} pitchers")
    
    console.print("🎉 PDI scoring completed!")


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def link_outcomes(ctx, season):
    """Link PDI scores to batter outcomes using supervised and causal models."""
    
    console.print(Panel.fit(f"🔗 Linking PDI to Outcomes - Season {season}", style="bold red"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Loading data...", total=None)
        
        # Load pairs data with PDI
        pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_with_pdi_{season}.parquet"
        pairs_df = pd.read_parquet(pairs_path)
        
        progress.update(task, description="Training supervised models...")
        
        # Train supervised models
        from src.outcome_linkage.outcome_linkage import OutcomeLinkageModel
        linkage_model = OutcomeLinkageModel(ctx.obj['config'])
        supervised_results = linkage_model.train_supervised_models(pairs_df)
        
        progress.update(task, description="Performing causal analysis...")
        
        # Causal analysis
        causal_results = linkage_model.causal_analysis(pairs_df)
        
        progress.update(task, description="Generating partial dependence...")
        
        # Partial dependence
        partial_dep = linkage_model.generate_partial_dependence(pairs_df)
        
        progress.update(task, description="Saving models...")
        
        # Save models
        linkage_model.save_models(season)
        
        # Generate report
        report = linkage_model.generate_outcome_report(pairs_df, season)
        report_path = Path(ctx.obj['config_data']['paths']['reports']) / "metrics" / f"outcome_linkage_report_{season}.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        console.print(f"✅ Trained models for {len(supervised_results)} outcomes")
    
    console.print("🎉 Outcome linkage completed!")


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def leaderboards(ctx, season):
    """Generate leaderboards and visualizations."""
    
    console.print(Panel.fit(f"Generating Leaderboards - Season {season}", style="bold cyan"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Loading data...", total=None)
        
        # Load data
        pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_with_pdi_{season}.parquet"
        pitcher_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pitcher_pdi_{season}.parquet"
        sequence_path = Path(ctx.obj['config_data']['paths']['processed']) / f"sequence_pdi_{season}.parquet"
        
        pairs_df = pd.read_parquet(pairs_path)
        pitcher_stats = pd.read_parquet(pitcher_path)
        sequence_stats = pd.read_parquet(sequence_path)
        
        progress.update(task, description="Creating visualizations...")
        
        # Create visualizations
        if TunnelVisualizer and LeaderboardVisualizer:
            tunnel_viz = TunnelVisualizer(ctx.obj['config'])
            leaderboard_viz = LeaderboardVisualizer(ctx.obj['config'])
            
            # Create output directory
            output_dir = Path(ctx.obj['config_data']['paths']['reports']) / "figures" / f"season_{season}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate visualizations
            tunnel_map = tunnel_viz.create_tunnel_map(
                pairs_df, 
                save_path=output_dir / "tunnel_map.html"
            )
            
            sequence_heatmap = tunnel_viz.create_pitch_sequence_heatmap(
                sequence_stats,
                save_path=output_dir / "sequence_heatmap.html"
            )
            
            pitcher_leaderboard = leaderboard_viz.create_pitcher_leaderboard(
                pitcher_stats,
                save_path=output_dir / "pitcher_leaderboard.html"
            )
            
            correlation_plot = leaderboard_viz.create_outcome_correlation_plot(
                pairs_df,
                save_path=output_dir / "outcome_correlations.html"
            )
            
            distribution_plot = leaderboard_viz.create_pdi_distribution_plot(
                pairs_df,
                save_path=output_dir / "pdi_distributions.html"
            )
            
            console.print(f"Generated visualizations in {output_dir}")
        else:
            console.print("TunnelVisualizer or LeaderboardVisualizer not available. Skipping visualization generation.")
    
    console.print("Leaderboards and visualizations completed!")


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def eda(ctx, season):
    """Generate exploratory data analysis reports."""
    
    console.print(Panel.fit(f"🔍 Exploratory Data Analysis - Season {season}", style="bold magenta"))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Loading data...", total=None)
        
        # Load data
        pairs_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pairs_with_pdi_{season}.parquet"
        pairs_df = pd.read_parquet(pairs_path)
        
        progress.update(task, description="Generating EDA report...")
        
        # Generate EDA report
        eda_report = f"""
# Exploratory Data Analysis - Season {season}

## Dataset Overview
- Total pitch pairs: {len(pairs_df):,}
- Unique pitchers: {pairs_df['pitcher_t'].nunique():,}
- Unique batters: {pairs_df['batter_t'].nunique():,}
- Date range: {pairs_df['game_date_t'].min()} to {pairs_df['game_date_t'].max()}

## PDI Score Distribution
- Mean PDI: {pairs_df['pdi_final'].mean():.3f}
- Median PDI: {pairs_df['pdi_final'].median():.3f}
- Standard Deviation: {pairs_df['pdi_final'].std():.3f}
- Min PDI: {pairs_df['pdi_final'].min():.3f}
- Max PDI: {pairs_df['pdi_final'].max():.3f}

## Outcome Statistics
"""
        
        # Add outcome statistics
        outcomes = ['whiff_t1', 'chase_t1', 'weak_contact_t1', 'xwoba_t1']
        for outcome in outcomes:
            if outcome in pairs_df.columns:
                if outcome in ['whiff_t1', 'chase_t1', 'weak_contact_t1']:
                    rate = pairs_df[outcome].mean()
                    eda_report += f"- {outcome.replace('_t1', '').title()} Rate: {rate:.3f}\n"
                else:
                    mean_val = pairs_df[outcome].mean()
                    std_val = pairs_df[outcome].std()
                    eda_report += f"- {outcome.replace('_t1', '').title()}: {mean_val:.3f} ± {std_val:.3f}\n"
        
        # Save report
        report_path = Path(ctx.obj['config_data']['paths']['reports']) / "eda" / f"eda_report_{season}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write(eda_report)
        
        console.print(f"✅ Generated EDA report: {report_path}")
    
    console.print("🎉 EDA completed!")


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def full_pipeline(ctx, season):
    """Run the complete PDI analysis pipeline."""
    
    console.print(Panel.fit(f"🚀 Running Full PDI Pipeline - Season {season}", style="bold green"))
    
    # Run all steps
    ctx.invoke(data, seasons=[season])
    ctx.invoke(pairs, season=season)
    ctx.invoke(train_contrastive, season=season)
    ctx.invoke(score_pdi, season=season)
    ctx.invoke(link_outcomes, season=season)
    ctx.invoke(leaderboards, season=season)
    ctx.invoke(eda, season=season)
    
    console.print(Panel.fit("🎉 Full Pipeline Completed!", style="bold green"))


@cli.command()
@click.option('--season', type=int, required=True, help='Season to process')
@click.pass_context
def summary(ctx, season):
    """Display a summary of PDI analysis results."""
    
    console.print(Panel.fit(f"📋 PDI Analysis Summary - Season {season}", style="bold blue"))
    
    try:
        # Load results
        pitcher_path = Path(ctx.obj['config_data']['paths']['processed']) / f"pitcher_pdi_{season}.parquet"
        pitcher_stats = pd.read_parquet(pitcher_path)
        
        # Create summary table
        table = Table(title=f"Top 10 Pitchers by PDI - Season {season}")
        table.add_column("Rank", style="cyan")
        table.add_column("Pitcher ID", style="magenta")
        table.add_column("PDI Score", style="green")
        table.add_column("Total Pairs", style="yellow")
        table.add_column("Whiff Rate", style="red")
        
        # Add top 10 pitchers
        top_pitchers = pitcher_stats.head(10)
        for i, (_, row) in enumerate(top_pitchers.iterrows(), 1):
            table.add_row(
                str(i),
                str(row['pitcher_t']),
                f"{row['pdi_final_mean']:.3f}",
                str(row['total_pairs']),
                f"{row['whiff_t1_mean']:.3f}"
            )
        
        console.print(table)
        
        # Display key statistics
        console.print(f"\n📊 Key Statistics:")
        console.print(f"- Total pitchers analyzed: {len(pitcher_stats):,}")
        console.print(f"- Mean PDI score: {pitcher_stats['pdi_final_mean'].mean():.3f}")
        console.print(f"- Highest PDI score: {pitcher_stats['pdi_final_mean'].max():.3f}")
        console.print(f"- Lowest PDI score: {pitcher_stats['pdi_final_mean'].min():.3f}")
        
    except FileNotFoundError:
        console.print(f"❌ No results found for season {season}. Run the pipeline first.")


if __name__ == '__main__':
    cli()
