"""
Supervised and causal models linking PDI to batter outcomes.

This module implements both supervised learning models and causal inference
methods to establish the relationship between PDI and batter performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
import xgboost as xgb
import statsmodels.api as sm
from statsmodels.formula.api import logit
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class OutcomeLinkageModel:
    """Models linking PDI to batter outcomes."""
    
    def __init__(self, config_path: str = "config/base.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.link_config = self.config['link']
        self.paths = self.config['paths']
        self.outcomes = self.link_config['outcomes']
        
        # Model storage
        self.models = {}
        self.feature_importance = {}
        self.validation_scores = {}
    
    def prepare_features(self, pairs_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare features for outcome prediction models.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        logger.info("Preparing features for outcome prediction...")
        
        # Base features
        feature_cols = [
            'pdi_final', 'pdi_engineered', 'pdi_learned', 'deception_potential',
            'early_similarity_score', 'late_divergence_score',
            'release_distance_3d', 'velocity_cosine_similarity',
            'plate_location_distance', 'movement_distance', 'speed_difference',
            'pitch_type_change', 'pitch_group_change'
        ]
        
        # Context features
        context_cols = [
            'balls_t', 'strikes_t', 'total_count', 'bases_occupied_t', 'outs_t',
            'platoon_advantage_t', 'late_inning_t', 'close_game', 'high_pressure'
        ]
        
        # Add available features
        available_features = []
        for col in feature_cols + context_cols:
            if col in pairs_df.columns:
                available_features.append(col)
        
        # Create feature matrix
        feature_matrix = pairs_df[available_features].copy()
        
        # Handle missing values
        feature_matrix = feature_matrix.fillna(feature_matrix.median())
        
        # Add categorical features
        if 'pitch_type_t' in pairs_df.columns:
            pitch_type_dummies = pd.get_dummies(pairs_df['pitch_type_t'], prefix='pitch_type')
            feature_matrix = pd.concat([feature_matrix, pitch_type_dummies], axis=1)
            available_features.extend(pitch_type_dummies.columns.tolist())
        
        if 'pitch_type_t1' in pairs_df.columns:
            pitch_type_t1_dummies = pd.get_dummies(pairs_df['pitch_type_t1'], prefix='pitch_type_t1')
            feature_matrix = pd.concat([feature_matrix, pitch_type_t1_dummies], axis=1)
            available_features.extend(pitch_type_t1_dummies.columns.tolist())
        
        logger.info(f"Prepared {len(available_features)} features for modeling")
        
        return feature_matrix, available_features
    
    def train_supervised_models(self, pairs_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Train supervised learning models for outcome prediction.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            Dictionary with trained models and results
        """
        logger.info("Training supervised models for outcome prediction...")
        
        # Prepare features
        feature_matrix, feature_names = self.prepare_features(pairs_df)
        
        results = {}
        
        for outcome in self.outcomes:
            if f"{outcome}_t1" not in pairs_df.columns:
                logger.warning(f"Outcome {outcome} not found in data")
                continue
            
            logger.info(f"Training models for outcome: {outcome}")
            
            # Prepare target
            target = pairs_df[f"{outcome}_t1"]
            
            # Handle binary outcomes
            if outcome in ['whiff', 'chase', 'weak_contact']:
                target = target.astype(int)
                
                # Check if we have both classes
                if target.nunique() < 2:
                    logger.warning(f"Outcome {outcome} has only one class, skipping")
                    continue
                
                # Split data with stratification
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        feature_matrix, target, test_size=self.link_config['test_size'],
                        random_state=self.config['seed'], stratify=target
                    )
                except ValueError as e:
                    logger.warning(f"Stratification failed for {outcome}: {e}. Using random split.")
                    X_train, X_test, y_train, y_test = train_test_split(
                        feature_matrix, target, test_size=self.link_config['test_size'],
                        random_state=self.config['seed']
                    )
                
                # Double-check training set has both classes
                if y_train.nunique() < 2:
                    logger.warning(f"Training set for {outcome} has only one class, skipping")
                    continue
                
                # Train multiple models
                models = {
                    'logistic': LogisticRegression(random_state=self.config['seed'], max_iter=1000),
                    'random_forest': RandomForestClassifier(
                        n_estimators=100, random_state=self.config['seed'], n_jobs=-1
                    ),
                    'gradient_boosting': GradientBoostingClassifier(
                        n_estimators=100, random_state=self.config['seed']
                    ),
                    'lightgbm': lgb.LGBMClassifier(
                        n_estimators=100, random_state=self.config['seed'], verbose=-1
                    ),
                    'xgboost': xgb.XGBClassifier(
                        n_estimators=100, random_state=self.config['seed'], eval_metric='logloss'
                    )
                }
                
                outcome_results = {}
                
                for model_name, model in models.items():
                    logger.info(f"Training {model_name} for {outcome}")
                    
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    y_pred = model.predict(X_test)
                    
                    # Calculate metrics
                    auc = roc_auc_score(y_test, y_pred_proba)
                    
                    # Cross-validation
                    cv_scores = cross_val_score(
                        model, feature_matrix, target, 
                        cv=StratifiedKFold(n_splits=self.link_config['cv_folds'], 
                                         random_state=self.config['seed'], shuffle=True),
                        scoring='roc_auc'
                    )
                    
                    # Feature importance
                    if hasattr(model, 'feature_importances_'):
                        importance = model.feature_importances_
                    elif hasattr(model, 'coef_'):
                        importance = np.abs(model.coef_[0])
                    else:
                        importance = np.zeros(len(feature_names))
                    
                    outcome_results[model_name] = {
                        'model': model,
                        'auc': auc,
                        'cv_mean': cv_scores.mean(),
                        'cv_std': cv_scores.std(),
                        'feature_importance': dict(zip(feature_names, importance)),
                        'predictions': y_pred_proba,
                        'test_labels': y_test
                    }
                
                # Select best model
                best_model_name = max(outcome_results.keys(), 
                                    key=lambda x: outcome_results[x]['cv_mean'])
                best_model = outcome_results[best_model_name]
                
                results[outcome] = {
                    'best_model_name': best_model_name,
                    'best_model': best_model['model'],
                    'auc': best_model['auc'],
                    'cv_mean': best_model['cv_mean'],
                    'cv_std': best_model['cv_std'],
                    'feature_importance': best_model['feature_importance'],
                    'all_models': outcome_results
                }
                
                logger.info(f"Best model for {outcome}: {best_model_name} "
                           f"(AUC: {best_model['auc']:.3f}, CV: {best_model['cv_mean']:.3f})")
            
            # Handle continuous outcomes
            elif outcome in ['xwoba', 'rv100']:
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    feature_matrix, target, test_size=self.link_config['test_size'],
                    random_state=self.config['seed']
                )
                
                # Train regression models
                models = {
                    'lightgbm_reg': lgb.LGBMRegressor(
                        n_estimators=100, random_state=self.config['seed'], verbose=-1
                    ),
                    'xgboost_reg': xgb.XGBRegressor(
                        n_estimators=100, random_state=self.config['seed']
                    )
                }
                
                outcome_results = {}
                
                for model_name, model in models.items():
                    logger.info(f"Training {model_name} for {outcome}")
                    
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    
                    # Calculate metrics
                    r2 = model.score(X_test, y_test)
                    
                    # Cross-validation
                    cv_scores = cross_val_score(
                        model, feature_matrix, target, 
                        cv=self.link_config['cv_folds'],
                        scoring='r2'
                    )
                    
                    # Feature importance
                    importance = model.feature_importances_
                    
                    outcome_results[model_name] = {
                        'model': model,
                        'r2': r2,
                        'cv_mean': cv_scores.mean(),
                        'cv_std': cv_scores.std(),
                        'feature_importance': dict(zip(feature_names, importance)),
                        'predictions': y_pred,
                        'test_labels': y_test
                    }
                
                # Select best model
                best_model_name = max(outcome_results.keys(), 
                                    key=lambda x: outcome_results[x]['cv_mean'])
                best_model = outcome_results[best_model_name]
                
                results[outcome] = {
                    'best_model_name': best_model_name,
                    'best_model': best_model['model'],
                    'r2': best_model['r2'],
                    'cv_mean': best_model['cv_mean'],
                    'cv_std': best_model['cv_std'],
                    'feature_importance': best_model['feature_importance'],
                    'all_models': outcome_results
                }
                
                logger.info(f"Best model for {outcome}: {best_model_name} "
                           f"(R²: {best_model['r2']:.3f}, CV: {best_model['cv_mean']:.3f})")
        
        self.models = results
        return results
    
    def causal_analysis(self, pairs_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform causal analysis using fixed-effects regression.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            Dictionary with causal analysis results
        """
        logger.info("Performing causal analysis...")
        
        causal_results = {}
        
        # Prepare data for causal analysis
        analysis_df = pairs_df.copy()
        
        # Create treatment variable (high PDI vs low PDI)
        pdi_threshold_high = analysis_df['pdi_final'].quantile(0.67)  # Top tertile
        pdi_threshold_low = analysis_df['pdi_final'].quantile(0.33)  # Bottom tertile
        
        analysis_df['high_pdi'] = (analysis_df['pdi_final'] >= pdi_threshold_high).astype(int)
        analysis_df['low_pdi'] = (analysis_df['pdi_final'] <= pdi_threshold_low).astype(int)
        
        # Add fixed effects
        analysis_df['pitcher_fe'] = analysis_df['pitcher_t'].astype('category')
        analysis_df['batter_fe'] = analysis_df['batter_t'].astype('category')
        analysis_df['count_fe'] = analysis_df['count_t'].astype('category')
        analysis_df['zone_fe'] = analysis_df['zone_t'].astype('category')
        
        for outcome in self.outcomes:
            if f"{outcome}_t1" not in analysis_df.columns:
                continue
            
            logger.info(f"Performing causal analysis for {outcome}")
            
            # Prepare regression data
            reg_data = analysis_df[[
                f"{outcome}_t1", 'pdi_final', 'high_pdi', 'low_pdi',
                'balls_t', 'strikes_t', 'bases_occupied_t', 'outs_t',
                'platoon_advantage_t', 'late_inning_t', 'close_game',
                'pitcher_fe', 'batter_fe', 'count_fe', 'zone_fe'
            ]].dropna()
            
            if len(reg_data) < 1000:  # Need sufficient data
                logger.warning(f"Insufficient data for causal analysis of {outcome}")
                continue
            
            # Fixed-effects regression
            if outcome in ['whiff', 'chase', 'weak_contact']:
                # Logistic regression for binary outcomes
                formula = f"{outcome}_t1 ~ pdi_final + balls_t + strikes_t + bases_occupied_t + " \
                         f"outs_t + platoon_advantage_t + late_inning_t + close_game + " \
                         f"C(pitcher_fe) + C(batter_fe) + C(count_fe) + C(zone_fe)"
                
                try:
                    model = logit(formula, data=reg_data).fit(disp=0)
                    
                    # Extract PDI coefficient
                    pdi_coef = model.params.get('pdi_final', 0)
                    pdi_pvalue = model.pvalues.get('pdi_final', 1)
                    
                    causal_results[outcome] = {
                        'model': model,
                        'pdi_coefficient': pdi_coef,
                        'pdi_pvalue': pdi_pvalue,
                        'model_summary': model.summary(),
                        'n_observations': len(reg_data)
                    }
                    
                except Exception as e:
                    logger.error(f"Error in causal analysis for {outcome}: {e}")
                    causal_results[outcome] = {'error': str(e)}
            
            else:
                # Linear regression for continuous outcomes
                formula = f"{outcome}_t1 ~ pdi_final + balls_t + strikes_t + bases_occupied_t + " \
                         f"outs_t + platoon_advantage_t + late_inning_t + close_game + " \
                         f"C(pitcher_fe) + C(batter_fe) + C(count_fe) + C(zone_fe)"
                
                try:
                    model = sm.OLS.from_formula(formula, data=reg_data).fit()
                    
                    # Extract PDI coefficient
                    pdi_coef = model.params.get('pdi_final', 0)
                    pdi_pvalue = model.pvalues.get('pdi_final', 1)
                    
                    causal_results[outcome] = {
                        'model': model,
                        'pdi_coefficient': pdi_coef,
                        'pdi_pvalue': pdi_pvalue,
                        'model_summary': model.summary(),
                        'n_observations': len(reg_data)
                    }
                    
                except Exception as e:
                    logger.error(f"Error in causal analysis for {outcome}: {e}")
                    causal_results[outcome] = {'error': str(e)}
        
        return causal_results
    
    def generate_partial_dependence(self, pairs_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Generate partial dependence plots for PDI effects.
        
        Args:
            pairs_df: DataFrame with pitch pairs and PDI scores
            
        Returns:
            Dictionary with partial dependence results
        """
        logger.info("Generating partial dependence analysis...")
        
        partial_dependence = {}
        
        # Prepare features
        feature_matrix, feature_names = self.prepare_features(pairs_df)
        
        for outcome in self.outcomes:
            if f"{outcome}_t1" not in pairs_df.columns:
                continue
            
            if outcome not in self.models:
                continue
            
            logger.info(f"Generating partial dependence for {outcome}")
            
            # Create PDI range
            pdi_range = np.linspace(
                pairs_df['pdi_final'].min(),
                pairs_df['pdi_final'].max(),
                50
            )
            
            # Calculate partial dependence
            predictions = []
            
            for pdi_val in pdi_range:
                # Create modified feature matrix with PDI set to current value
                modified_features = feature_matrix.copy()
                modified_features['pdi_final'] = pdi_val
                
                # Make predictions
                if outcome in ['whiff', 'chase', 'weak_contact']:
                    pred_proba = self.models[outcome]['best_model'].predict_proba(modified_features)[:, 1]
                    predictions.append(pred_proba.mean())
                else:
                    pred = self.models[outcome]['best_model'].predict(modified_features)
                    predictions.append(pred.mean())
            
            # Create partial dependence DataFrame
            partial_dependence[outcome] = pd.DataFrame({
                'pdi_value': pdi_range,
                'predicted_outcome': predictions
            })
        
        return partial_dependence
    
    def save_models(self, season: int):
        """Save trained models to disk."""
        
        models_path = Path(self.paths['models'])
        
        for outcome, model_info in self.models.items():
            model_path = models_path / f"{outcome}_model.pkl"
            
            # Save the best model
            best_model = model_info['best_model']
            
            import pickle
            with open(model_path, 'wb') as f:
                pickle.dump(best_model, f)
        
        logger.info(f"Saved models for season {season}")
    
    def generate_outcome_report(self, pairs_df: pd.DataFrame, season: int) -> str:
        """Generate comprehensive outcome linkage report."""
        
        report = f"""
# Outcome Linkage Analysis Report - Season {season}

## Model Performance Summary

"""
        
        # Add supervised model results
        for outcome, model_info in self.models.items():
            if 'auc' in model_info:
                report += f"### {outcome.upper()} Prediction\n"
                report += f"- Best Model: {model_info['best_model_name']}\n"
                report += f"- AUC: {model_info['auc']:.3f}\n"
                report += f"- CV Score: {model_info['cv_mean']:.3f} ± {model_info['cv_std']:.3f}\n\n"
            elif 'r2' in model_info:
                report += f"### {outcome.upper()} Prediction\n"
                report += f"- Best Model: {model_info['best_model_name']}\n"
                report += f"- R²: {model_info['r2']:.3f}\n"
                report += f"- CV Score: {model_info['cv_mean']:.3f} ± {model_info['cv_std']:.3f}\n\n"
        
        # Add feature importance
        report += "## Feature Importance (Top 10)\n\n"
        for outcome, model_info in self.models.items():
            report += f"### {outcome.upper()}\n"
            importance = model_info['feature_importance']
            top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            
            for feature, imp in top_features:
                report += f"- {feature}: {imp:.3f}\n"
            report += "\n"
        
        return report


def main():
    """CLI entry point for outcome linkage analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Link PDI to batter outcomes")
    parser.add_argument("--season", type=int, required=True, help="Season to process")
    parser.add_argument("--config", default="config/base.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load pairs data with PDI
    pairs_path = Path("data/processed") / f"pairs_with_pdi_{args.season}.parquet"
    pairs_df = pd.read_parquet(pairs_path)
    
    # Train models
    linkage_model = OutcomeLinkageModel(args.config)
    supervised_results = linkage_model.train_supervised_models(pairs_df)
    
    # Causal analysis
    causal_results = linkage_model.causal_analysis(pairs_df)
    
    # Partial dependence
    partial_dep = linkage_model.generate_partial_dependence(pairs_df)
    
    # Save models
    linkage_model.save_models(args.season)
    
    # Generate report
    report = linkage_model.generate_outcome_report(pairs_df, args.season)
    
    # Save report
    report_path = Path("reports/metrics") / f"outcome_linkage_report_{args.season}.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"Outcome linkage analysis completed for season {args.season}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
