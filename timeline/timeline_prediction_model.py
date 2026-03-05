"""
PMG Issue AI Pipeline - Timeline Prediction Training Module
Includes new SHAP explanation functionality for timeline reasoning
"""

import os
import sys
import json
import logging
import traceback
import pandas as pd
import numpy as np
import lightgbm as lgb
import requests
import urllib3
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import shap
import warnings
import pickle

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_settings
from embeddings.embedding_manager import EmbeddingManager
from embeddings.model_manager import ModelManager

# Disable warnings and SSL warnings
warnings.filterwarnings('ignore')
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)


class TimelineTrainingError(Exception):
    """Custom exception for timeline training errors"""
    pass


class TimelineModel:
    """
    Timeline prediction model using centralized model and embedding management
    Complete implementation with training capabilities from original timeline_model.py
    """
    
    def __init__(self, model_manager, embedding_manager, llm_config: Dict[str, Any] = None, use_hybrid_prediction=False):
        """
        Initialize the timeline model
        
        Args:
            model_manager: Instance of ModelManager for model persistence
            embedding_manager: Instance of EmbeddingManager for embeddings
            llm_config: LLM API configuration for SHAP explanations
            use_hybrid_prediction: Whether to use hybrid predictions (ML + similar issues)
        """
        self.model_manager = model_manager
        self.embedding_manager = embedding_manager
        self.use_hybrid_prediction = use_hybrid_prediction
        
        # LLM configuration for SHAP explanations
        if llm_config:
            self.llm_url = llm_config.get('url')
            self.llm_token = llm_config.get('token')
            self.llm_model = llm_config.get('model')
            self.llm_timeout = llm_config.get('timeout', 30)
        else:
            # Fallback to original configuration
            self.llm_url = "https://apis.airawat.cdac.in/negd/v1/chat/completions"
            self.llm_token = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJ5YUtYUGtLZ1lKSUNqRTg3dHUwVnBUS3R5UUhxaUk1cyJ9.wJbzY_YRXGBug9sO1EYSwiCkRrI1bKnOL3uxSITxV94"
            self.llm_model = "meta/llama-3.2-11b-vision-instruct"
            self.llm_timeout = 30
        
        # Model components (same as original)
        self.model = None
        self.feature_columns = None
        self.categorical_encoders = {}
        self.numerical_scaler = StandardScaler()
        self.shap_explainer = None
        self.feature_importance = None
        
        # Try to load existing model
        self._load_trained_model()
        
        logger.info("TimelineModel initialized")
    
    def _load_trained_model(self):
        """Load existing trained model if available"""
        try:
            model_artifacts = self.model_manager.load_model('timeline_prediction_model')
            
            if model_artifacts:
                self.model = model_artifacts.get('model')
                self.feature_columns = model_artifacts.get('feature_columns')
                self.categorical_encoders = model_artifacts.get('categorical_encoders', {})
                self.feature_importance = model_artifacts.get('feature_importance')
                
                logger.info("Loaded existing timeline prediction model")
                return True
            else:
                logger.info("No existing timeline model found")
                return False
                
        except Exception as e:
            logger.error(f"Error loading timeline model: {e}")
            return False
    
    def _save_trained_model(self):
        """Save the trained model"""
        try:
            model_artifacts = {
                'model': self.model,
                'feature_columns': self.feature_columns,
                'categorical_encoders': self.categorical_encoders,
                'feature_importance': self.feature_importance,
                'use_hybrid_prediction': self.use_hybrid_prediction
            }
            
            metadata = {
                'model_type': 'timeline_prediction',
                'feature_count': len(self.feature_columns) if self.feature_columns else 0,
                'use_hybrid_prediction': self.use_hybrid_prediction,
                'trained_at': pd.Timestamp.now().isoformat()
            }
            
            success = self.model_manager.save_model(
                'timeline_prediction_model', 
                model_artifacts, 
                metadata
            )
            
            if success:
                logger.info("Timeline model saved successfully")
            else:
                logger.error("Failed to save timeline model")
                
            return success
            
        except Exception as e:
            logger.error(f"Error saving timeline model: {e}")
            return False
    
    def _get_days_issue_open(self, issue_data: Dict[str, Any]) -> Optional[int]:
        """Calculate days since issue was created (same as original)"""
        try:
            creation_date = issue_data.get('issueCreationDate')
            if not creation_date:
                return None
            
            if isinstance(creation_date, str):
                # Handle different date formats
                for fmt in ['%Y-%m-%d', '%Y-%m-%d %H:%M:%S', '%d-%m-%Y', '%d/%m/%Y']:
                    try:
                        created = pd.to_datetime(creation_date, format=fmt)
                        break
                    except:
                        continue
                else:
                    created = pd.to_datetime(creation_date)
            else:
                created = pd.to_datetime(creation_date)
            
            days_open = (pd.Timestamp.now() - created).days
            return max(0, days_open)
            
        except Exception as e:
            logger.warning(f"Could not calculate days open: {e}")
            return None
    
    def prepare_features(self, df: pd.DataFrame, create_embeddings: bool = True) -> Tuple[pd.DataFrame, pd.Series, List[str], List[int]]:
        """
        Prepare features from DataFrame (exact same as original)
        
        Args:
            df: DataFrame with issue data
            create_embeddings: Whether to create text embeddings
            
        Returns:
            Tuple of (X, y, feature_names, categorical_indices)
        """
        logger.info("Preparing features for training/prediction")
        
        # Feature lists - exact same as original
        numerical_features = [
            'feat_project_cost', 'feat_time_overrun_percent', 'feat_delay_risk_score',
            'feat_urgency_score', 'feat_stakeholder_complexity', 'feat_physical_progress',
            'feat_financial_progress', 'feat_delay_time', 'feat_diff_resolved_start',
            'feat_diff_tentative_start', 'feat_diff_hold_start', 'feat_diff_today_hold',
            'feat_diff_today_pending_pmg', 'feat_diff_today_pending_rm_rs',
            'feat_diff_today_tentative', 'similar_avg_resolution_time',
            'similar_median_resolution_time', 'similar_min_resolution_time',
            'similar_max_resolution_time', 'similar_std_resolution_time',
            'similar_avg_similarity_score', 'similar_1_resolution_time_days',
            'similar_2_resolution_time_days', 'similar_3_resolution_time_days',
            'similar_1_similarity_score', 'similar_2_similarity_score',
            'similar_3_similarity_score', 'similar_1_stakeholder_complexity',
            'similar_2_stakeholder_complexity', 'similar_3_stakeholder_complexity',
            'similar_1_delay_risk_score', 'similar_2_delay_risk_score',
            'similar_3_delay_risk_score', 'similar_1_urgency_score',
            'similar_2_urgency_score', 'similar_3_urgency_score',
            'similar_1_time_overrun_percent', 'similar_2_time_overrun_percent',
            'similar_3_time_overrun_percent', 'similar_1_project_delay_years',
            'similar_2_project_delay_years', 'similar_3_project_delay_years'
        ]
        
        categorical_features = [
            'feat_issue_category', 'feat_sector', 'feat_region', 'feat_project_stage',
            'feat_responsible_authority', 'feat_manual_issue_type',
            'feat_manual_stakeholder_complexity', 'feat_manual_resolution_strategy',
            'feat_manual_timeline_criticality', 'feat_manual_geographic_scope',
            'feat_manual_bureaucratic_complexity', 'feat_manual_environmental_impact',
            'feat_manual_financial_complexity', 'feat_manual_seasonal_dependency',
            'feat_manual_public_sensitivity', 'feat_manual_legal_risk',
            'feat_manual_tech_dependency', 'feat_manual_infrastructure_type',
            'feat_manual_displacement_scale', 'feat_clustering_issue_pattern',
            'feat_clustering_root_cause', 'feat_clustering_solution_approach',
            'feat_clustering_recurrence_pattern', 'feat_clustering_stakeholder_pattern',
            'feat_clustering_communication_urgency', 'feat_clustering_evolution_stage',
            'similar_1_manual_issue_type', 'similar_2_manual_issue_type',
            'similar_3_manual_issue_type', 'similar_1_manual_timeline_criticality',
            'similar_2_manual_timeline_criticality', 'similar_3_manual_timeline_criticality',
            'similar_1_clustering_root_cause', 'similar_2_clustering_root_cause',
            'similar_3_clustering_root_cause', 'similar_1_sector', 'similar_2_sector',
            'similar_3_sector'
        ]
        
        # Select available features
        available_numerical = [f for f in numerical_features if f in df.columns]
        available_categorical = [f for f in categorical_features if f in df.columns]
        
        logger.info(f"Available numerical features: {len(available_numerical)}")
        logger.info(f"Available categorical features: {len(available_categorical)}")
        
        # Create feature matrix - numerical
        X_numerical = df[available_numerical].copy()

        # Convert to numeric
        for col in X_numerical.columns:
            X_numerical[col] = pd.to_numeric(X_numerical[col], errors='coerce')
        
        # Handle missing values in numerical features
        X_numerical = X_numerical.fillna(X_numerical.median())
        
        # Create text embeddings if requested
        if create_embeddings:
            embeddings_df = self.embedding_manager.create_text_embeddings_for_timeline_model(df)
            X_numerical = pd.concat([X_numerical, embeddings_df], axis=1)
            logger.info(f"Added {embeddings_df.shape[1]} embedding features")
        
        # Create feature matrix - categorical (Label Encoding for LightGBM)
        X_categorical = pd.DataFrame()
        categorical_indices = []
        
        for i, cat_feat in enumerate(available_categorical):
            if cat_feat in df.columns:
                # Fill missing values with 'Unknown'
                cat_data = df[cat_feat].fillna('Unknown').astype(str)
                
                # Label encode
                if cat_feat not in self.categorical_encoders:
                    le = LabelEncoder()
                    encoded = le.fit_transform(cat_data)
                    self.categorical_encoders[cat_feat] = le
                else:
                    le = self.categorical_encoders[cat_feat]
                    # Handle unseen categories
                    encoded = []
                    for val in cat_data:
                        if val in le.classes_:
                            encoded.append(le.transform([val])[0])
                        else:
                            encoded.append(-1)  # Unknown category
                    encoded = np.array(encoded)
                
                X_categorical[cat_feat] = encoded
                categorical_indices.append(len(X_numerical.columns) + i)
        
        # Combine numerical and categorical
        X = pd.concat([X_numerical, X_categorical], axis=1)
        
        # Target variable - convert to numeric
        if 'resolution_time_days' in df.columns:
            y = pd.to_numeric(df['resolution_time_days'], errors='coerce')
        else:
            logger.info(f"Unresolved example, hence no Y variable")
            y = 0
        
        # Store feature names and categorical indices
        feature_names = X.columns.tolist()
        
        logger.info(f"Total features: {len(feature_names)}")
        logger.info(f"Feature matrix shape: {X.shape}")
        
        return X, y, feature_names, categorical_indices
    
    def train_model(self, X_train, y_train, X_test, y_test, categorical_indices):
        """
        Train LightGBM regression model (exact same as original)
        """
        logger.info("Training LightGBM model...")
        
        # LightGBM parameters (the parameters are tuned using grid search, in future there should be a hyper parameter module integrated in the pipeline)
        # First the hyper parameters optimization should run and the best params should be used to refresh the training (enhancement for future).
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 63,
            'learning_rate': 0.02,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'max_depth': 10,
            'min_child_samples': 10,
            'verbose': -1,
            'random_state': 42
        }
        
        # Create datasets with categorical features
        train_data = lgb.Dataset(
            X_train, 
            label=y_train,
            categorical_feature=categorical_indices,
            free_raw_data=False
        )
        test_data = lgb.Dataset(
            X_test, 
            label=y_test, 
            reference=train_data,
            categorical_feature=categorical_indices,
            free_raw_data=False
        )
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, test_data],
            valid_names=['train', 'test'],
            callbacks=[
                lgb.log_evaluation(period=100)
            ]
        )
        
        logger.info(f"Training completed with {self.model.num_trees()} trees")
        logger.info(f"Final train RMSE: {self.model.best_score['train']['rmse']:.2f} days")
        logger.info(f"Final test RMSE: {self.model.best_score['test']['rmse']:.2f} days")
        
        # Save the trained model
        self._save_trained_model()
        
        return self.model
    
    def evaluate_model(self, X_train, y_train, X_test, y_test):
        """
        Evaluate model performance (same as original)
        """
        logger.info("Evaluating model performance")
        
        # Make predictions
        train_preds = self.model.predict(X_train)
        test_preds = self.model.predict(X_test)
        train_preds = np.maximum(train_preds, 0)
        test_preds = np.maximum(test_preds, 0)
        
        # Calculate metrics
        results = {}
        for name, y_true, y_pred in [
            ('Training', y_train, train_preds),
            ('Test', y_test, test_preds)
        ]:
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            
            results[name.lower()] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'mape': mape
            }
            
            logger.info(f"{name} Results:")
            logger.info(f"  MAE: {mae:.2f} days")
            logger.info(f"  RMSE: {rmse:.2f} days")
            logger.info(f"  R²: {r2:.3f}")
            logger.info(f"  MAPE: {mape:.1f}%")
        
        # Store feature importance
        if self.model:
            importance = self.model.feature_importance(importance_type='gain')
            self.feature_importance = dict(zip(self.feature_columns, importance))
        
        return results
    
    def train_from_data(self, df, data_file: str, test_size: float = 0.05, create_embeddings: bool = True):
        """
        Complete training pipeline from data file (exact same as original)
        
        Args:
            df: DataFrame with training data
            data_file: Path to JSON file with training data  
            test_size: Fraction of data to use for testing
            create_embeddings: Whether to create text embeddings
        """
        logger.info(f"Starting training pipeline from {data_file}")
        
        # Filter to issues with resolution_time_days
        df = df[df['resolution_time_days'].notna()].copy()
        logger.info(f"Training on {len(df)} issues with resolution times")
        
        # Prepare features
        X, y, feature_names, categorical_indices = self.prepare_features(df, create_embeddings=create_embeddings)
        self.feature_columns = feature_names
        
        # Train-test split
        X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
            X, y, df, test_size=test_size, random_state=42
        )
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        
        # Train model
        self.train_model(X_train, y_train, X_test, y_test, categorical_indices)
        
        # Evaluate model
        results = self.evaluate_model(X_train, y_train, X_test, y_test)
        
        logger.info("Training pipeline completed successfully")
        return results
    
    def _call_llm_api(self, prompt: str) -> str:
        """Call LLM API for SHAP explanations"""
        headers = {
            "Authorization": f"Bearer {self.llm_token}",
            "Cookie": "SERVERID=api-manager",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}],
        }
        
        try:
            response = requests.post(self.llm_url, headers=headers, json=payload, verify=False, timeout=self.llm_timeout)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            return "LLM analysis not available"
    
    def generate_timeline_reasoning(self, issue_data: Dict[str, Any], predicted_days: float, 
                                  top_shap_features: List[Dict[str, Any]], 
                                  similar_issues_data: Dict[str, Any] = None) -> str:
        """
        Generate crisp 3-4 bullet points explaining why the model predicted this timeline
        Uses SHAP features and similar issues data to provide reasoning
        
        Args:
            issue_data: Current issue data
            predicted_days: Predicted timeline in days
            top_shap_features: Top SHAP features driving the prediction
            similar_issues_data: Similar issues data from lookup
            
        Returns:
            String with 3-4 bullet points explaining the timeline prediction
        """
        logger.info("Generating timeline reasoning with SHAP features and similar issues")
        
        try:
            # Prepare SHAP features information
            shap_features_text = ""
            similar_features_text = ""
            other_features_text = ""
            
            for i, feat in enumerate(top_shap_features[:5]):
                feature_name = feat.get('feature', '')
                shap_value = feat.get('shap_value', 0)
                
                if 'similar' in feature_name.lower():
                    if not similar_features_text:
                        similar_features_text = f"Similar issues features: {feature_name} (impact: {shap_value:.2f})"
                    else:
                        similar_features_text += f", {feature_name} (impact: {shap_value:.2f})"
                else:
                    if not other_features_text:
                        other_features_text = f"Key factors: {feature_name} (impact: {shap_value:.2f})"
                    else:
                        other_features_text += f", {feature_name} (impact: {shap_value:.2f})"
            
            # Prepare similar issues information
            similar_issues_info = ""
            if similar_issues_data:
                similar_times = []
                for i in range(1, 4):
                    sim_time = similar_issues_data.get(f'similarIssue{i}ResolutionTime', '')
                    if sim_time and sim_time != '':
                        try:
                            similar_times.append(int(float(sim_time)))
                        except:
                            pass
                
                if similar_times:
                    avg_similar_time = np.mean(similar_times)
                    similar_issues_info = f"Similar issues took {avg_similar_time:.0f} days on average (range: {min(similar_times)}-{max(similar_times)} days)"
            
            # Create prompt for LLM
            prompt = f"""You are an AI timeline prediction expert. Based on the machine learning model analysis, provide exactly 3-4 crisp bullet points explaining why this infrastructure project issue is predicted to take {predicted_days:.0f} days to resolve.

**ISSUE DETAILS:**
- Issue Type: {issue_data.get('feat_manual_issue_type', 'Unknown')}
- Issue Description: {issue_data.get('issueDescription', 'No description')[:200]}...
- Sector: {issue_data.get('feat_sector', 'Unknown')}
- Timeline Criticality: {issue_data.get('feat_manual_timeline_criticality', 'Unknown')}
- Root Cause: {issue_data.get('feat_clustering_root_cause', 'Unknown')}

**MODEL ANALYSIS:**
- Predicted Timeline: {predicted_days:.0f} days
- {similar_features_text if similar_features_text else 'No similar issues features in top factors'}
- {other_features_text if other_features_text else 'No other key factors identified'}

**SIMILAR ISSUES CONTEXT:**
{similar_issues_info if similar_issues_info else 'No similar issues data available'}

**INSTRUCTIONS:**
Provide exactly 3-4 bullet points (use • symbol) that explain:
1. Primary factor driving the timeline prediction
2. How similar issues influence this prediction 
3. Key risk/complexity factors affecting timeline
4. Any project-specific factors impacting duration

Keep each bullet point concise (max 15-20 words). Focus on actionable insights. Do not repeat the predicted timeline number."""

            # Get LLM response
            response = self._call_llm_api(prompt)
            
            # Clean and format response
            lines = response.strip().split('\n')
            bullet_points = []
            
            for line in lines:
                line = line.strip()
                if line and (line.startswith('•') or line.startswith('-') or line.startswith('*')):
                    # Clean the bullet point
                    clean_line = line.lstrip('•-* ').strip()
                    if clean_line:
                        bullet_points.append(f"• {clean_line}")
            
            # If no proper bullet points found, create from the response
            if not bullet_points:
                # Split response into sentences and take first 3-4
                sentences = [s.strip() for s in response.split('.') if s.strip()]
                bullet_points = [f"• {s}" for s in sentences[:3]]
            
            # Ensure we have 3-4 bullet points
            if len(bullet_points) < 3:
                # Add default points if needed
                if not any('similar' in bp.lower() for bp in bullet_points):
                    bullet_points.append(f"• Similar issues in this category typically resolve in {predicted_days:.0f} days")
                if len(bullet_points) < 3:
                    bullet_points.append(f"• Model considers {len(top_shap_features)} key factors for this prediction")
            
            # Limit to 4 bullet points
            bullet_points = bullet_points[:4]
            
            reasoning = '\n'.join(bullet_points)
            logger.info("Timeline reasoning generated successfully")
            return reasoning
            
        except Exception as e:
            logger.error(f"Error generating timeline reasoning: {e}")
            # Return fallback reasoning
            return f"• Model predicts {predicted_days:.0f} days based on historical patterns\n• Similar issues and project complexity are key factors\n• Timeline may vary based on stakeholder coordination\n• Regular monitoring recommended for timeline adjustments"


class TimelineTrainingPipeline:
    """
    Main class for timeline prediction model training
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the timeline training pipeline
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.settings = get_settings(config_path)
        
        # Setup logging
        self._setup_logging()
        
        # Get configurations
        embeddings_config = self.settings.get_embeddings_config()
        llm_config = self.settings.get_llm_api_config()
        timeline_config = self.settings.get_timeline_config()
        
        # Initialize managers
        self.embedding_manager = EmbeddingManager(
            model_name=embeddings_config.get('model_name', 'all-MiniLM-L6-v2'),
            embeddings_dir=self.settings.get('data_paths.embeddings_dir'),
            cache_enabled=embeddings_config.get('cache_enabled', True)
        )
        
        self.model_manager = ModelManager(
            models_dir=self.settings.get('data_paths.models_dir')
        )
        
        # Initialize timeline model
        self.timeline_model = TimelineModel(
            model_manager=self.model_manager,
            embedding_manager=self.embedding_manager,
            llm_config=llm_config,
            use_hybrid_prediction=timeline_config.get('use_hybrid_prediction', False)
        )
        
        # Data paths
        self.all_issues_features_file = self.settings.get('data_paths.all_issues_features_file')
        self.resolved_issues_features_file = self.settings.get('data_paths.resolved_issues_features_file')
        self.timeline_model_file = self.settings.get('data_paths.timeline_model_file')
        
        # Training configuration
        self.test_size = timeline_config.get('test_size', 0.2)
        self.random_state = timeline_config.get('random_state', 42)
        self.create_embeddings = timeline_config.get('create_embeddings', True)
        
        self.logger.info("TimelineTrainingPipeline initialized successfully")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration"""
        log_config = self.settings.get_logging_config()
        log_dir = log_config.get('logs_path', 'logs/')
        
        # Create logs directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup file handler
        log_file = Path(log_dir) / "timeline_prediction_training.log"
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, log_config.get('level', 'INFO')),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler() if log_config.get('enable_console_logging', True) else logging.NullHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Logging initialized. Log file: {log_file}")
    
    def _validate_inputs(self) -> None:
        """
        Validate that required input files exist
        
        Raises:
            TimelineTrainingError: If required inputs are missing
        """
        self.logger.info("Validating input requirements...")
        
        # Check if resolved issues features file exists
        if not os.path.exists(self.resolved_issues_features_file):
            raise TimelineTrainingError(
                f"Resolved issues features file not found: {self.resolved_issues_features_file}. "
                "Please run feature engineering and similar issues stages first."
            )
        
        # Validate file is not empty
        try:
            with open(self.resolved_issues_features_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if not data:
                    raise TimelineTrainingError("Resolved issues features file is empty")
                
                self.logger.info(f"Found {len(data)} resolved issues for training")
                
        except json.JSONDecodeError:
            raise TimelineTrainingError("Resolved issues features file contains invalid JSON")
        except Exception as e:
            raise TimelineTrainingError(f"Error reading resolved issues features file: {e}")
        
        self.logger.info("Input validation successful")
    
    def _load_training_data(self) -> pd.DataFrame:
        """
        Load resolved issues data for training
        
        Returns:
            DataFrame with resolved issues data
            
        Raises:
            TimelineTrainingError: If loading fails
        """
        self.logger.info(f"Loading training data from: {self.resolved_issues_features_file}")
        
        try:
            with open(self.resolved_issues_features_file, 'r', encoding='utf-8') as f:
                resolved_issues = json.load(f)
            
            df = pd.DataFrame(resolved_issues)
            self.logger.info(f"Loaded {len(df)} resolved issues for training")
            
            return df
            
        except Exception as e:
            raise TimelineTrainingError(f"Failed to load training data: {e}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete timeline model training process
        
        Returns:
            Dictionary containing training results and model info
            
        Raises:
            TimelineTrainingError: If any step fails
        """
        start_time = datetime.now()
        self.logger.info("="*80)
        self.logger.info("STARTING PMG ISSUE AI PIPELINE - TIMELINE MODEL TRAINING")
        self.logger.info("="*80)
        
        try:
            # Step 1: Validate inputs
            self._validate_inputs()
            
            # Step 2: Load training data
            training_df = self._load_training_data()
            
            # Step 3: Train the model
            self.logger.info("Starting model training...")
            training_results = self.timeline_model.train_from_data(
                df=training_df,
                data_file=self.resolved_issues_features_file,
                test_size=self.test_size,
                create_embeddings=True
            )
            
            # Calculate execution time
            execution_time = datetime.now() - start_time
            
            # Prepare results
            final_results = {
                "status": "success",
                "execution_time": str(execution_time),
                "training_data_size": len(training_df),
                "model_performance": training_results,
                "model_info": {
                    "model_type": "LightGBM Regression",
                    "feature_count": len(self.timeline_model.feature_columns) if self.timeline_model.feature_columns else 0,
                    "use_hybrid_prediction": self.timeline_model.use_hybrid_prediction,
                    "create_embeddings": self.create_embeddings
                },
                "model_file": self.timeline_model_file
            }
            
            self.logger.info("="*80)
            self.logger.info("TIMELINE MODEL TRAINING COMPLETED SUCCESSFULLY")
            self.logger.info(f"Training data size: {len(training_df)}")
            self.logger.info(f"Model features: {len(self.timeline_model.feature_columns) if self.timeline_model.feature_columns else 0}")
            self.logger.info(f"Test RMSE: {training_results.get('test', {}).get('rmse', 'N/A'):.2f} days")
            self.logger.info(f"Test R²: {training_results.get('test', {}).get('r2', 'N/A'):.3f}")
            self.logger.info(f"Execution time: {execution_time}")
            self.logger.info("="*80)
            
            return final_results
            
        except Exception as e:
            execution_time = datetime.now() - start_time
            error_msg = f"Timeline model training failed after {execution_time}: {e}"
            self.logger.error(error_msg)
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            raise TimelineTrainingError(error_msg)


def main():
    """
    Main function to run timeline model training
    Can be called independently or as part of the pipeline
    """
    try:
        pipeline = TimelineTrainingPipeline()
        results = pipeline.run()
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())