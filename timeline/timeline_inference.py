"""
PMG Issue AI Pipeline - Timeline Prediction Inference Module
Handles timeline prediction for all issues using trained model
"""

import os
import sys
import json
import logging
import traceback
import pandas as pd
import numpy as np
import requests
import urllib3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
import shap
import warnings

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


class TimelinePredictionError(Exception):
    """Custom exception for timeline prediction errors"""
    pass


class TimelinePredictionInference:
    """
    Main class for timeline prediction inference on all issues
    Uses trained model to predict timelines and generate reasoning
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the timeline prediction inference
        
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
        
        # LLM configuration for reasoning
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
        
        # Load trained model
        self.model = None
        self.feature_columns = None
        self.categorical_encoders = {}
        self.shap_explainer = None
        self.use_hybrid_prediction = timeline_config.get('use_hybrid_prediction', False)
        
        self._load_trained_model()
        
        # Data paths
        self.all_issues_features_file = self.settings.get('data_paths.all_issues_features_file')
        self.similar_issues_output_file = self.settings.get('data_paths.similar_issues_file')
        self.timeline_predictions_output_file = self.settings.get('data_paths.timeline_predictions_file')
        
        self.logger.info("TimelinePredictionInference initialized successfully")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration"""
        log_config = self.settings.get_logging_config()
        log_dir = log_config.get('logs_path', 'logs/')
        
        # Create logs directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup file handler
        log_file = Path(log_dir) / "timeline_prediction_inference.log"
        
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
    
    def _load_trained_model(self):
        """Load existing trained model"""
        try:
            model_artifacts = self.model_manager.load_model('timeline_prediction_model')
            
            if model_artifacts:
                self.model = model_artifacts.get('model')
                self.feature_columns = model_artifacts.get('feature_columns')
                self.categorical_encoders = model_artifacts.get('categorical_encoders', {})
                self.use_hybrid_prediction = model_artifacts.get('use_hybrid_prediction', False)
                
                self.logger.info("Loaded existing timeline prediction model")
                self.logger.info(f"Model features: {len(self.feature_columns) if self.feature_columns else 0}")
                return True
            else:
                raise TimelinePredictionError("No trained timeline model found. Please run training first.")
                
        except Exception as e:
            raise TimelinePredictionError(f"Error loading timeline model: {e}")
    
    def _validate_inputs(self) -> None:
        """
        Validate that required input files exist
        
        Raises:
            TimelinePredictionError: If required inputs are missing
        """
        self.logger.info("Validating input requirements...")
        
        # Check if all issues features file exists
        if not os.path.exists(self.all_issues_features_file):
            raise TimelinePredictionError(
                f"All issues features file not found: {self.all_issues_features_file}. "
                "Please run feature engineering and similar issues stages first."
            )
        
        # Check if similar issues output exists
        if not os.path.exists(self.similar_issues_output_file):
            raise TimelinePredictionError(
                f"Similar issues output file not found: {self.similar_issues_output_file}. "
                "Please run similar issues stage first."
            )
        
        # Validate files are not empty
        try:
            with open(self.all_issues_features_file, 'r', encoding='utf-8') as f:
                all_issues_data = json.load(f)
                if not all_issues_data:
                    raise TimelinePredictionError("All issues features file is empty")
                
                self.logger.info(f"Found {len(all_issues_data)} issues for prediction")
                
        except json.JSONDecodeError:
            raise TimelinePredictionError("All issues features file contains invalid JSON")
        except Exception as e:
            raise TimelinePredictionError(f"Error reading all issues features file: {e}")
        
        self.logger.info("Input validation successful")
    
    def _load_data(self) -> Dict[str, Any]:
        """
        Load all required data files
        
        Returns:
            Dictionary containing all loaded data
            
        Raises:
            TimelinePredictionError: If loading fails
        """
        self.logger.info("Loading data files...")
        
        try:
            # Load all issues features
            with open(self.all_issues_features_file, 'r', encoding='utf-8') as f:
                all_issues = json.load(f)
            self.logger.info(f"Loaded {len(all_issues)} all issues")
            
            # Load similar issues results
            with open(self.similar_issues_output_file, 'r', encoding='utf-8') as f:
                similar_issues_results = json.load(f)
            self.logger.info(f"Loaded {len(similar_issues_results)} similar issues results")
            
            return {
                'all_issues': all_issues,
                'similar_issues_results': similar_issues_results
            }
            
        except Exception as e:
            raise TimelinePredictionError(f"Failed to load data: {e}")
    
    def _create_similar_issues_lookup(self, similar_issues_results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Create a lookup dictionary for similar issues results
        
        Args:
            similar_issues_results: List of similar issues results
            
        Returns:
            Dictionary mapping issue keys to similar issues data
        """
        lookup = {}
        for result in similar_issues_results:
            project_id = result.get('projectId', '')
            issue_id = result.get('issueId', '')
            if project_id and issue_id:
                key = f"{project_id}_{issue_id}"
                lookup[key] = result
        
        self.logger.info(f"Created lookup for {len(lookup)} similar issues results")
        return lookup
    
    def _get_days_issue_open(self, issue_data: Dict[str, Any]) -> Optional[int]:
        """Calculate days since issue was created (exact same as original)"""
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
            self.logger.warning(f"Could not calculate days open: {e}")
            return None
    
    def _call_llm_api(self, prompt: str) -> str:
        """Call LLM API for timeline reasoning"""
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
    
    def _generate_timeline_reasoning(self, issue_data: Dict[str, Any], predicted_days: float, 
                                   top_shap_features: List[Dict[str, Any]], 
                                   similar_issues_data: Dict[str, Any] = None) -> str:
        """
        Generate crisp 3-4 bullet points explaining why the model predicted this timeline
        Uses SHAP features and similar issues data to provide reasoning
        """
        try:
            # Prepare SHAP features information
            shap_features_text = ""
            similar_features_text = ""
            other_features_text = ""
            
            for i, feat in enumerate(top_shap_features[:15]):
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
            prompt = f"""You are an AI timeline prediction expert. Based on the machine learning model analysis, provide exactly 2-3 concise lines explaining why this infrastructure project issue is predicted to take {predicted_days:.0f} days to resolve.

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
Provide exactly 2-3 concise lines (no bullet points) that explain the reasoning for this timeline prediction. Focus on key factors and be direct. Don't repeat the timeline number."""

            # Get LLM response
            response = self._call_llm_api(prompt)

            # Clean response - remove bullet points and format as 2-3 lines
            lines = [line.strip() for line in response.strip().split('\n') if line.strip()]
            clean_lines = []
            
            for line in lines:
                # Remove bullet points
                line = line.lstrip('•-*').strip()
                if line and len(clean_lines) < 3:
                    clean_lines.append(line)
            
            # If no clean lines, create fallback
            if not clean_lines:
                clean_lines = [
                    f"Model predicts {predicted_days:.0f} days based on historical patterns and issue complexity.",
                    f"Similar issues and project factors are key drivers for this timeline.",
                    f"Timeline may vary based on stakeholder coordination and implementation challenges."
                ]
            
            # Join with line breaks and limit to 3 lines
            reasoning = ' '.join(clean_lines[:3])
            return reasoning
            
        except Exception as e:
            logger.error(f"Error generating timeline reasoning: {e}")
            # Return fallback reasoning
            return f"• Model predicts {predicted_days:.0f} days based on historical patterns\n• Similar issues and project complexity are key factors\n• Timeline may vary based on stakeholder coordination\n• Regular monitoring recommended for timeline adjustments"
    
    def _predict_single_issue(self, issue_data: Dict[str, Any], similar_issues_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Predict timeline for a single issue (exact same logic as original predict_timeline)
        
        Args:
            issue_data: Dictionary containing issue information with features
            similar_issues_data: Similar issues data from lookup
            
        Returns:
            Dictionary with prediction results
        """
        try:
            if not self.model:
                raise Exception("No trained model available")
            
            # Convert single issue to DataFrame
            df = pd.DataFrame([issue_data])
            
            # Prepare features (exact same as original)
            from timeline.timeline_prediction_model import TimelineModel
            temp_model = TimelineModel(self.model_manager, self.embedding_manager)
            temp_model.categorical_encoders = self.categorical_encoders
            X, _, feature_names, categorical_indices = temp_model.prepare_features(df, create_embeddings=True)
            
            # Ensure feature columns match trained model
            if self.feature_columns and len(self.feature_columns) != len(feature_names):
                self.logger.warning(f"Feature count mismatch: trained={len(self.feature_columns)}, current={len(feature_names)}")
                # Reorder/pad features to match training
                if self.feature_columns:
                    # Create DataFrame with trained feature columns
                    X_aligned = pd.DataFrame(0, index=X.index, columns=self.feature_columns)
                    # Copy available features
                    for col in feature_names:
                        if col in self.feature_columns:
                            X_aligned[col] = X[col]
                    X = X_aligned
                    feature_names = self.feature_columns
            
            # Make prediction
            if isinstance(X, pd.DataFrame):
                X_array = X.values
            else:
                X_array = X

            prediction = self.model.predict(X_array)[0]

            # Ensure prediction is not negative
            if prediction < 0:
                self.logger.warning(f"Negative prediction {prediction:.1f} clipped to 0")
                prediction = 0
            
            # Apply logical constraint for open issues (exact same as original)
            days_open = self._get_days_issue_open(issue_data)
            if days_open is not None and days_open > prediction:
                min_additional_days = max(7, days_open * 0.15)  # At least 7 days or 15% more
                adjusted_prediction = days_open + min_additional_days
                
                prediction = adjusted_prediction
                
                timeline_confidence = 0.6
            else:
                timeline_confidence = 0.8
            
            # Calculate SHAP values for explanation
            top_factors = []
            try:
                if self.shap_explainer is None:
                    self.shap_explainer = shap.TreeExplainer(self.model)
                
                shap_values = self.shap_explainer.shap_values(X_array)[0]
                
                # Get top features
                feature_impacts = pd.DataFrame({
                    'feature': feature_names,
                    'shap_value': shap_values
                })
                feature_impacts['abs_impact'] = feature_impacts['shap_value'].abs()
                feature_impacts = feature_impacts.sort_values('abs_impact', ascending=False)
                
                top_factors = feature_impacts.head(10).to_dict('records')
                
            except Exception as e:
                self.logger.error(f"Error calculating SHAP values: {e}")
            
            # Get hybrid prediction if enabled (exact same as original)
            if self.use_hybrid_prediction and 'similar_avg_resolution_time' in issue_data:
                similar_avg = issue_data.get('similar_avg_resolution_time')
                if similar_avg and not pd.isna(similar_avg):
                    ml_weight = 0.6
                    hybrid_prediction = ml_weight * prediction + (1 - ml_weight) * similar_avg
                    prediction = hybrid_prediction
                    timeline_confidence = 0.9  # Higher confidence with hybrid
                    self.logger.info(f"Using hybrid prediction: {prediction:.1f} days")
            
            # Generate timeline reasoning
            timeline_reasoning = self._generate_timeline_reasoning(
                issue_data, prediction, top_factors, similar_issues_data
            )
            
            result = {
                'predicted_timeline_days': float(prediction),
                'timeline_confidence': timeline_confidence,
                'top_factors': top_factors,
                'timeline_reasoning': timeline_reasoning
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error predicting timeline: {e}")
            return {
                'predicted_timeline_days': 180.0,  # Default 6 months
                'timeline_confidence': 0.5,
                'top_factors': [],
                'timeline_reasoning': f"• Prediction error: {str(e)}\n• Using default timeline of 180 days\n• Please review issue data and model\n• Contact support for assistance"
            }
    
    def _process_single_issue(self, issue: Dict[str, Any], similar_issues_lookup: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process a single issue to predict timeline
        
        Args:
            issue: Issue data dictionary
            similar_issues_lookup: Lookup for similar issues data
            
        Returns:
            Dictionary with issue metadata and timeline prediction
        """
        issue_id = issue.get('issueId', 'Unknown')
        project_id = issue.get('projectId', 'Unknown')
        
        self.logger.info(f"Processing issue {issue_id} from project {project_id}")
        
        try:

            # Check if issue is "On Hold" - skip timeline prediction
            issue_status = issue.get('issueStatus', '').strip()
            is_on_hold = issue_status.lower() == 'on hold'

            if is_on_hold:
                self.logger.info(f"Issue {issue_id} is On Hold - skipping timeline prediction")
                return {
                    "projectId": project_id,
                    "issueId": issue_id,
                    "timeAiPredictedTimeline": "N/A",
                    "issueStartDate": issue.get('issueCreationDate', ''),
                    "predictedEndDate": "N/A",
                    "timelineReasoning": "Issue is currently on hold. No timeline prediction available until issue status changes to active."
                }
            
            # Get similar issues data for this issue
            issue_key = f"{project_id}_{issue_id}"
            similar_issues_data = similar_issues_lookup.get(issue_key, {})
            
            # Predict timeline
            prediction_result = self._predict_single_issue(issue, similar_issues_data)
            
            # Calculate dates
            issue_start_date = issue.get('issueCreationDate', '')
            predicted_end_date = ''
            
            if issue_start_date:
                try:
                    start_date = pd.to_datetime(issue_start_date)
                    predicted_days = int(prediction_result['predicted_timeline_days'])
                    end_date = start_date + pd.Timedelta(days=predicted_days)
                    predicted_end_date = end_date.strftime('%Y-%m-%d')
                except Exception as e:
                    self.logger.error(f"End date calculation failed: {e}")
                    predicted_end_date = "Date calculation failed"
            
            # Prepare result with exact required fields
            result = {
                "projectId": project_id,
                "issueId": issue_id,
                "timeAiPredictedTimeline": f"{prediction_result['predicted_timeline_days']:.0f}",
                "issueStartDate": issue_start_date,
                "predictedEndDate": predicted_end_date,
                "timelineReasoning": prediction_result['timeline_reasoning']
            }
            
            self.logger.info(f"Successfully processed issue {issue_id}: {prediction_result['predicted_timeline_days']:.0f} days")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing issue {issue_id}: {e}")
            # Return partial result with error information
            return {
                "projectId": project_id,
                "issueId": issue_id,
                "timeAiPredictedTimeline": "180",
                "issueStartDate": issue.get('issueCreationDate', ''),
                "predictedEndDate": "Error calculating date",
                "timelineReasoning": f"• Prediction error: {str(e)}\n• Using default timeline of 180 days\n• Please review issue data\n• Contact support for assistance",
                "processing_error": True
            }
    
    def _process_all_issues(self, all_issues: List[Dict[str, Any]], similar_issues_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process all issues to predict timelines
        
        Args:
            all_issues: List of all issues
            similar_issues_lookup: Lookup for similar issues data
            
        Returns:
            List of processed results
        """
        self.logger.info(f"Processing {len(all_issues)} issues for timeline prediction...")
        
        results = []
        successful_count = 0
        error_count = 0
        
        for i, issue in enumerate(all_issues, 1):
            try:
                self.logger.info(f"Processing issue {i}/{len(all_issues)}")
                
                result = self._process_single_issue(issue, similar_issues_lookup)
                results.append(result)
                
                if result.get('processing_error'):
                    error_count += 1
                else:
                    successful_count += 1
                
                # Log progress every 50 issues
                if i % 50 == 0:
                    self.logger.info(f"Progress: {i}/{len(all_issues)} issues processed "
                                   f"(Success: {successful_count}, Errors: {error_count})")
                
            except Exception as e:
                self.logger.error(f"Critical error processing issue {i}: {e}")
                error_count += 1
                
                # Add error result to maintain consistency
                results.append({
                    "projectId": "Unknown",
                    "issueId": f"Issue_{i}",
                    "timeAiPredictedTimeline": "180",
                    "issueStartDate": "",
                    "predictedEndDate": "Error",
                    "timelineReasoning": f"• Critical processing error\n• Using default timeline\n• Issue index: {i}\n• Contact support",
                    "processing_error": True
                })
        
        self.logger.info(f"Processing completed: {successful_count} successful, {error_count} errors")
        return results
    
    def _save_results(self, results: List[Dict[str, Any]]) -> str:
        """
        Save processing results to output file
        
        Args:
            results: List of processing results
            
        Returns:
            Path to output file
            
        Raises:
            TimelinePredictionError: If saving fails
        """
        self.logger.info("Saving results...")
        
        try:
            # Create output directory
            Path(self.timeline_predictions_output_file).parent.mkdir(parents=True, exist_ok=True)
            
            # Save results
            with open(self.timeline_predictions_output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Results saved successfully to: {self.timeline_predictions_output_file}")
            return self.timeline_predictions_output_file
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            raise TimelinePredictionError(f"Failed to save results: {e}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete timeline prediction inference process
        
        Returns:
            Dictionary containing execution results and output paths
            
        Raises:
            TimelinePredictionError: If any step fails
        """
        start_time = datetime.now()
        self.logger.info("="*80)
        self.logger.info("STARTING PMG ISSUE AI PIPELINE - TIMELINE PREDICTION INFERENCE")
        self.logger.info("="*80)
        
        try:
            # Step 1: Validate inputs
            self._validate_inputs()
            
            # Step 2: Load data
            data = self._load_data()
            
            # Step 3: Create similar issues lookup
            similar_issues_lookup = self._create_similar_issues_lookup(data['similar_issues_results'])
            
            # Step 4: Process all issues
            results = self._process_all_issues(data['all_issues'], similar_issues_lookup)
            
            # Step 5: Save results
            output_file = self._save_results(results)
            
            # Calculate execution time
            execution_time = datetime.now() - start_time
            
            # Count successful and error results
            successful_count = len([r for r in results if not r.get('processing_error')])
            error_count = len([r for r in results if r.get('processing_error')])
            
            # Prepare results
            final_results = {
                "status": "success",
                "execution_time": str(execution_time),
                "total_issues": len(data['all_issues']),
                "successful_processed": successful_count,
                "errors": error_count,
                "output_file": output_file,
                "model_info": {
                    "model_features": len(self.feature_columns) if self.feature_columns else 0,
                    "use_hybrid_prediction": self.use_hybrid_prediction
                }
            }
            
            self.logger.info("="*80)
            self.logger.info("TIMELINE PREDICTION INFERENCE COMPLETED SUCCESSFULLY")
            self.logger.info(f"Total issues processed: {len(data['all_issues'])}")
            self.logger.info(f"Successful: {successful_count}")
            self.logger.info(f"Errors: {error_count}")
            self.logger.info(f"Execution time: {execution_time}")
            self.logger.info(f"Results stored in: {output_file}")
            self.logger.info("="*80)
            
            return final_results
            
        except Exception as e:
            execution_time = datetime.now() - start_time
            error_msg = f"Timeline prediction inference failed after {execution_time}: {e}"
            self.logger.error(error_msg)
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            raise TimelinePredictionError(error_msg)


def main():
    """
    Main function to run timeline prediction inference
    Can be called independently or as part of the pipeline
    """
    try:
        inference = TimelinePredictionInference()
        results = inference.run()
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())