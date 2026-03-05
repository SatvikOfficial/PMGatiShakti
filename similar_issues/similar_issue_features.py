"""
PMG Issue AI Pipeline - Similar Issue Features Generator
Adds similar issue features to all issues and updates feature engineered files
"""

import os
import sys
import json
import logging
import traceback
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_settings
from embeddings.embedding_manager import EmbeddingManager


class SimilarIssueFeaturesError(Exception):
    """Custom exception for similar issue features errors"""
    pass


class SimilarIssueFeatureGenerator:
    """
    Main class for adding similar issue features to all issues
    Processes feature engineered data and updates it with similar issue features
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the similar issue features generator
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.settings = get_settings(config_path)
        
        # Setup logging
        self._setup_logging()
        
        # Get configurations
        embeddings_config = self.settings.get_embeddings_config()
        
        # Initialize embedding manager
        self.embedding_manager = EmbeddingManager(
            model_name=embeddings_config.get('model_name', 'all-MiniLM-L6-v2'),
            embeddings_dir=self.settings.get('data_paths.embeddings_dir'),
            cache_enabled=embeddings_config.get('cache_enabled', True)
        )
        
        # Data paths
        self.all_issues_features_file = self.settings.get('data_paths.all_issues_features_file')
        self.resolved_issues_features_file = self.settings.get('data_paths.resolved_issues_features_file')
        self.open_issues_features_file = self.settings.get('data_paths.open_issues_features_file')
        self.similar_issues_output_file = self.settings.get('data_paths.similar_issues_file')
        
        # Load resolved issues database for similarity search
        self.resolved_database_file = os.path.join(
            self.settings.get('data_paths.embeddings_dir'),
            "resolved_issues_database.json"
        )
        
        self.logger.info("SimilarIssueFeatureGenerator initialized successfully")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration"""
        log_config = self.settings.get_logging_config()
        log_dir = log_config.get('logs_path', 'logs/')
        
        # Create logs directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup file handler
        log_file = Path(log_dir) / "similar_issue_feature.log"
        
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
            SimilarIssueFeaturesError: If required inputs are missing
        """
        self.logger.info("Validating input requirements...")
        
        # Check if feature engineered files exist
        if not os.path.exists(self.all_issues_features_file):
            raise SimilarIssueFeaturesError(
                f"All issues features file not found: {self.all_issues_features_file}. "
                "Please run feature engineering stage first."
            )
        
        if not os.path.exists(self.resolved_issues_features_file):
            raise SimilarIssueFeaturesError(
                f"Resolved issues features file not found: {self.resolved_issues_features_file}. "
                "Please run feature engineering stage first."
            )
        
        if not os.path.exists(self.open_issues_features_file):
            raise SimilarIssueFeaturesError(
                f"Open issues features file not found: {self.open_issues_features_file}. "
                "Please run feature engineering stage first."
            )
        
        # Check if similar issues output exists
        if not os.path.exists(self.similar_issues_output_file):
            raise SimilarIssueFeaturesError(
                f"Similar issues output file not found: {self.similar_issues_output_file}. "
                "Please run similar issues stage first."
            )
        
        # Check if resolved issues database exists
        if not os.path.exists(self.resolved_database_file):
            raise SimilarIssueFeaturesError(
                f"Resolved issues database not found: {self.resolved_database_file}. "
                "Please run embeddings generation stage first."
            )
        
        self.logger.info("Input validation successful")
    
    def _load_data(self) -> Dict[str, Any]:
        """
        Load all required data files
        
        Returns:
            Dictionary containing all loaded data
            
        Raises:
            SimilarIssueFeaturesError: If loading fails
        """
        self.logger.info("Loading data files...")
        
        try:
            # Load all issues features
            with open(self.all_issues_features_file, 'r', encoding='utf-8') as f:
                all_issues = json.load(f)
            self.logger.info(f"Loaded {len(all_issues)} all issues")
            
            # Load resolved issues features
            with open(self.resolved_issues_features_file, 'r', encoding='utf-8') as f:
                resolved_issues = json.load(f)
            self.logger.info(f"Loaded {len(resolved_issues)} resolved issues")
            
            # Load open issues features
            with open(self.open_issues_features_file, 'r', encoding='utf-8') as f:
                open_issues = json.load(f)
            self.logger.info(f"Loaded {len(open_issues)} open issues")
            
            # Load similar issues results
            with open(self.similar_issues_output_file, 'r', encoding='utf-8') as f:
                similar_issues_results = json.load(f)
            self.logger.info(f"Loaded {len(similar_issues_results)} similar issues results")
            
            # Load resolved issues database for similarity search
            database_loaded = self.embedding_manager.load_database_and_embeddings(self.resolved_database_file)
            if not database_loaded:
                raise SimilarIssueFeaturesError("Failed to load resolved issues database")
            
            all_resolved_db_issues = self.embedding_manager.get_database_issues()
            self.logger.info(f"Loaded {len(all_resolved_db_issues)} resolved database issues")
            
            return {
                'all_issues': all_issues,
                'resolved_issues': resolved_issues,
                'open_issues': open_issues,
                'similar_issues_results': similar_issues_results,
                'resolved_db_issues': all_resolved_db_issues
            }
            
        except Exception as e:
            raise SimilarIssueFeaturesError(f"Failed to load data: {e}")
    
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
    
    def _create_database_lookup(self, resolved_db_issues: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Create a lookup dictionary for resolved database issues
        
        Args:
            resolved_db_issues: List of resolved database issues
            
        Returns:
            Dictionary mapping issue keys to database issues
        """
        lookup = {}
        for issue in resolved_db_issues:
            issue_key = issue.get('issue_key', '')
            if issue_key:
                lookup[issue_key] = issue
            else:
                # Fallback: create key from projectId and issueId
                project_id = issue.get('projectId', '')
                issue_id = issue.get('issueId', '')
                if project_id and issue_id:
                    key = f"{project_id}_{issue_id}"
                    lookup[key] = issue
        
        self.logger.info(f"Created database lookup for {len(lookup)} issues")
        return lookup
    
    def add_similar_issue_features(self, issue_data: Dict[str, Any], similar_issues_data: Dict[str, Any], 
                                 db_lookup: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Add similar issue features to the current issue data
        This preserves the exact logic from similar_issues_model.py add_similar_issue_features method
        
        Args:
            issue_data: Current issue data
            similar_issues_data: Similar issues data from lookup
            db_lookup: Database lookup for resolved issues
            
        Returns:
            Updated issue data with similar issue features
        """
        self.logger.debug("Adding similar issue features to current issue")
        
        try:
            # Add individual similar issue features (same logic as original)
            for idx in range(1, 4):  # Only top 3 similar issues
                similar_project_id = similar_issues_data.get(f'similarIssue{idx}ProjectId', '')
                similar_issue_id = similar_issues_data.get(f'similarIssue{idx}IssueId', '')
                
                if similar_project_id and similar_issue_id:
                    # Create issue key to find in database
                    similar_issue_key = f"{similar_project_id}_{similar_issue_id}"
                    similar_issue = db_lookup.get(similar_issue_key)
                    
                    if similar_issue:
                        # Add features (same logic as original add_similar_issue_features)
                        issue_data[f'similar_{idx}_resolution_time_days'] = similar_issue.get('resolution_time_days')
                        issue_data[f'similar_{idx}_similarity_score'] = similar_issues_data.get(f'similarIssue{idx}SimilarityScore', 0)
                        
                        # Key features from similar issue
                        issue_data[f'similar_{idx}_stakeholder_complexity'] = similar_issue.get('feat_stakeholder_complexity')
                        issue_data[f'similar_{idx}_delay_risk_score'] = similar_issue.get('feat_delay_risk_score')
                        issue_data[f'similar_{idx}_urgency_score'] = similar_issue.get('feat_urgency_score')
                        issue_data[f'similar_{idx}_time_overrun_percent'] = similar_issue.get('feat_time_overrun_percent')
                        issue_data[f'similar_{idx}_project_delay_years'] = similar_issue.get('feat_project_delay_years')
                        
                        # Categorical features
                        issue_data[f'similar_{idx}_manual_issue_type'] = similar_issue.get('feat_manual_issue_type')
                        issue_data[f'similar_{idx}_manual_timeline_criticality'] = similar_issue.get('feat_manual_timeline_criticality')
                        issue_data[f'similar_{idx}_clustering_root_cause'] = similar_issue.get('feat_clustering_root_cause')
                        issue_data[f'similar_{idx}_sector'] = similar_issue.get('feat_sector')
                    else:
                        # Set default values if similar issue not found
                        issue_data[f'similar_{idx}_resolution_time_days'] = None
                        issue_data[f'similar_{idx}_similarity_score'] = 0
                        issue_data[f'similar_{idx}_stakeholder_complexity'] = None
                        issue_data[f'similar_{idx}_delay_risk_score'] = None
                        issue_data[f'similar_{idx}_urgency_score'] = None
                        issue_data[f'similar_{idx}_time_overrun_percent'] = None
                        issue_data[f'similar_{idx}_project_delay_years'] = None
                        issue_data[f'similar_{idx}_manual_issue_type'] = None
                        issue_data[f'similar_{idx}_manual_timeline_criticality'] = None
                        issue_data[f'similar_{idx}_clustering_root_cause'] = None
                        issue_data[f'similar_{idx}_sector'] = None
                else:
                    # Set default values if no similar issue found
                    issue_data[f'similar_{idx}_resolution_time_days'] = None
                    issue_data[f'similar_{idx}_similarity_score'] = 0
                    issue_data[f'similar_{idx}_stakeholder_complexity'] = None
                    issue_data[f'similar_{idx}_delay_risk_score'] = None
                    issue_data[f'similar_{idx}_urgency_score'] = None
                    issue_data[f'similar_{idx}_time_overrun_percent'] = None
                    issue_data[f'similar_{idx}_project_delay_years'] = None
                    issue_data[f'similar_{idx}_manual_issue_type'] = None
                    issue_data[f'similar_{idx}_manual_timeline_criticality'] = None
                    issue_data[f'similar_{idx}_clustering_root_cause'] = None
                    issue_data[f'similar_{idx}_sector'] = None
            
            # Add aggregate features from all similar issues (same logic as original)
            resolution_times = []
            similarity_scores = []
            
            for idx in range(1, 4):  # Top 3 only
                similar_project_id = similar_issues_data.get(f'similarIssue{idx}ProjectId', '')
                similar_issue_id = similar_issues_data.get(f'similarIssue{idx}IssueId', '')
                
                if similar_project_id and similar_issue_id:
                    similar_issue_key = f"{similar_project_id}_{similar_issue_id}"
                    similar_issue = db_lookup.get(similar_issue_key)
                    
                    if similar_issue:
                        res_time = similar_issue.get('resolution_time_days')
                        if res_time is not None:
                            try:
                                resolution_times.append(float(res_time))
                            except (ValueError, TypeError):
                                pass
                    
                    # Add similarity score
                    sim_score = similar_issues_data.get(f'similarIssue{idx}SimilarityScore', 0)
                    if sim_score:
                        try:
                            similarity_scores.append(float(sim_score))
                        except (ValueError, TypeError):
                            pass
            
            # Calculate aggregate resolution time features (same logic as original)
            if resolution_times:
                issue_data['similar_avg_resolution_time'] = np.mean(resolution_times)
                issue_data['similar_median_resolution_time'] = np.median(resolution_times)
                issue_data['similar_min_resolution_time'] = np.min(resolution_times)
                issue_data['similar_max_resolution_time'] = np.max(resolution_times)
                issue_data['similar_std_resolution_time'] = np.std(resolution_times) if len(resolution_times) > 1 else 0
            else:
                issue_data['similar_avg_resolution_time'] = None
                issue_data['similar_median_resolution_time'] = None
                issue_data['similar_min_resolution_time'] = None
                issue_data['similar_max_resolution_time'] = None
                issue_data['similar_std_resolution_time'] = None
            
            # Average similarity score (same logic as original)
            issue_data['similar_avg_similarity_score'] = np.mean(similarity_scores) if similarity_scores else 0
            
            return issue_data
            
        except Exception as e:
            self.logger.error(f"Error adding similar issue features: {e}")
            # Return original issue data if error occurs (same as original)
            return issue_data
    
    def _process_issues_list(self, issues_list: List[Dict[str, Any]], list_name: str, 
                           similar_issues_lookup: Dict[str, Dict[str, Any]], 
                           db_lookup: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a list of issues to add similar issue features
        
        Args:
            issues_list: List of issues to process
            list_name: Name of the list for logging
            similar_issues_lookup: Lookup for similar issues data
            db_lookup: Lookup for database issues
            
        Returns:
            Updated list of issues with similar issue features
        """
        self.logger.info(f"Processing {len(issues_list)} {list_name}...")
        
        updated_issues = []
        successful_count = 0
        error_count = 0
        
        for i, issue in enumerate(issues_list, 1):
            try:
                project_id = issue.get('projectId', '')
                issue_id = issue.get('issueId', '')
                issue_key = f"{project_id}_{issue_id}"
                
                # Find similar issues data for this issue
                similar_issues_data = similar_issues_lookup.get(issue_key, {})
                
                if similar_issues_data:
                    # Add similar issue features
                    updated_issue = self.add_similar_issue_features(issue, similar_issues_data, db_lookup)
                    updated_issues.append(updated_issue)
                    successful_count += 1
                else:
                    # No similar issues data found, add with default values
                    self.logger.warning(f"No similar issues data found for {issue_key}")
                    updated_issue = self.add_similar_issue_features(issue, {}, db_lookup)
                    updated_issues.append(updated_issue)
                    error_count += 1
                
                # Log progress every 100 issues
                if i % 100 == 0:
                    self.logger.info(f"Progress: {i}/{len(issues_list)} {list_name} processed "
                                   f"(Success: {successful_count}, Missing data: {error_count})")
                
            except Exception as e:
                self.logger.error(f"Error processing {list_name} issue {i}: {e}")
                # Add original issue without features
                updated_issues.append(issue)
                error_count += 1
        
        self.logger.info(f"Completed {list_name}: {successful_count} successful, {error_count} errors/missing")
        return updated_issues
    
    def _save_updated_files(self, data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
        """
        Save updated feature engineered files
        
        Args:
            data: Dictionary containing updated data
            
        Returns:
            Dictionary with saved file paths
            
        Raises:
            SimilarIssueFeaturesError: If saving fails
        """
        self.logger.info("Saving updated feature engineered files...")
        
        try:
            saved_files = {}
            
            # Save all issues features file
            with open(self.all_issues_features_file, 'w', encoding='utf-8') as f:
                json.dump(data['all_issues'], f, indent=2, ensure_ascii=False)
            saved_files['all_issues'] = self.all_issues_features_file
            
            # Save resolved issues features file
            with open(self.resolved_issues_features_file, 'w', encoding='utf-8') as f:
                json.dump(data['resolved_issues'], f, indent=2, ensure_ascii=False)
            saved_files['resolved_issues'] = self.resolved_issues_features_file
            
            # Save open issues features file
            with open(self.open_issues_features_file, 'w', encoding='utf-8') as f:
                json.dump(data['open_issues'], f, indent=2, ensure_ascii=False)
            saved_files['open_issues'] = self.open_issues_features_file
            
            self.logger.info("Updated feature engineered files saved successfully:")
            for key, path in saved_files.items():
                self.logger.info(f"  - {key}: {path}")
            
            return saved_files
            
        except Exception as e:
            self.logger.error(f"Error saving updated files: {e}")
            raise SimilarIssueFeaturesError(f"Failed to save updated files: {e}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete similar issue features generation process
        
        Returns:
            Dictionary containing execution results and output paths
            
        Raises:
            SimilarIssueFeaturesError: If any step fails
        """
        start_time = datetime.now()
        self.logger.info("="*80)
        self.logger.info("STARTING PMG ISSUE AI PIPELINE - SIMILAR ISSUE FEATURES GENERATION")
        self.logger.info("="*80)
        
        try:
            # Step 1: Validate inputs
            self._validate_inputs()
            
            # Step 2: Load all data
            data = self._load_data()
            
            # Step 3: Create lookups
            similar_issues_lookup = self._create_similar_issues_lookup(data['similar_issues_results'])
            db_lookup = self._create_database_lookup(data['resolved_db_issues'])
            
            # Step 4: Process all issues lists
            updated_all_issues = self._process_issues_list(
                data['all_issues'], 'all issues', similar_issues_lookup, db_lookup
            )
            
            updated_resolved_issues = self._process_issues_list(
                data['resolved_issues'], 'resolved issues', similar_issues_lookup, db_lookup
            )
            
            updated_open_issues = self._process_issues_list(
                data['open_issues'], 'open issues', similar_issues_lookup, db_lookup
            )
            
            # Step 5: Save updated files
            updated_data = {
                'all_issues': updated_all_issues,
                'resolved_issues': updated_resolved_issues,
                'open_issues': updated_open_issues
            }
            
            saved_files = self._save_updated_files(updated_data)
            
            # Calculate execution time
            execution_time = datetime.now() - start_time
            
            # Prepare results
            final_results = {
                "status": "success",
                "execution_time": str(execution_time),
                "processed_counts": {
                    "all_issues": len(updated_all_issues),
                    "resolved_issues": len(updated_resolved_issues),
                    "open_issues": len(updated_open_issues)
                },
                "updated_files": saved_files,
                "similar_issues_data": {
                    "similar_issues_results_count": len(data['similar_issues_results']),
                    "resolved_db_issues_count": len(data['resolved_db_issues'])
                }
            }
            
            self.logger.info("="*80)
            self.logger.info("SIMILAR ISSUE FEATURES GENERATION COMPLETED SUCCESSFULLY")
            self.logger.info(f"All issues updated: {len(updated_all_issues)}")
            self.logger.info(f"Resolved issues updated: {len(updated_resolved_issues)}")
            self.logger.info(f"Open issues updated: {len(updated_open_issues)}")
            self.logger.info(f"Execution time: {execution_time}")
            self.logger.info("Updated feature engineered files with similar issue features")
            self.logger.info("="*80)
            
            return final_results
            
        except Exception as e:
            execution_time = datetime.now() - start_time
            error_msg = f"Similar issue features generation failed after {execution_time}: {e}"
            self.logger.error(error_msg)
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            raise SimilarIssueFeaturesError(error_msg)


def main():
    """
    Main function to run similar issue features generation
    Can be called independently or as part of the pipeline
    """
    try:
        generator = SimilarIssueFeatureGenerator()
        results = generator.run()
        
        print("\nSimilar Issue Features Generation Results:")
        print("="*50)
        print(f"Status: {results['status']}")
        print(f"All Issues Updated: {results['processed_counts']['all_issues']}")
        print(f"Resolved Issues Updated: {results['processed_counts']['resolved_issues']}")
        print(f"Open Issues Updated: {results['processed_counts']['open_issues']}")
        print(f"Execution Time: {results['execution_time']}")
        print("Updated Files:")
        for key, path in results['updated_files'].items():
            print(f"  - {key}: {path}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())