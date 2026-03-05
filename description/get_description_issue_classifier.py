"""
PMG Issue AI Pipeline - Issue Description and Classification Generator
Main script that processes all issues to generate descriptions and classifications
"""

import os
import sys
import json
import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_settings
from description.description import DescriptionModel
from description.issue_classifier import ClassificationModel


class DescriptionClassificationError(Exception):
    """Custom exception for description and classification errors"""
    pass


class IssueDescriptionClassifier:
    """
    Main class for generating descriptions and classifications for all issues
    Processes merged issues data and outputs results with issue metadata
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the description and classification generator
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.settings = get_settings(config_path)
        
        # Setup logging
        self._setup_logging()
        
        # Get LLM configuration
        llm_config = self.settings.get_llm_api_config()
        
        # Initialize models
        self.description_model = DescriptionModel(llm_config)
        self.classification_model = ClassificationModel(llm_config)
        
        # Data paths
        self.merged_issues_file = self.settings.get('data_paths.merged_issues_file')
        self.descriptions_output_file = self.settings.get('data_paths.descriptions_file')
        self.classifications_output_file = self.settings.get('data_paths.classifications_file')
        
        self.logger.info("IssueDescriptionClassifier initialized successfully")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration"""
        log_config = self.settings.get_logging_config()
        log_dir = log_config.get('logs_path', 'logs/')
        
        # Create logs directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup file handler
        log_file = Path(log_dir) / "get_issue_description_classifier.log"
        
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
            DescriptionClassificationError: If required inputs are missing
        """
        self.logger.info("Validating input requirements...")
        
        # Check if merged issues file exists
        if not os.path.exists(self.merged_issues_file):
            raise DescriptionClassificationError(
                f"Merged issues file not found: {self.merged_issues_file}. "
                "Please run preprocessing stage first."
            )
        
        # Validate file is not empty
        try:
            with open(self.merged_issues_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if not data:
                    raise DescriptionClassificationError("Merged issues file is empty")
                
                self.logger.info(f"Found {len(data)} issues for processing")
                
        except json.JSONDecodeError:
            raise DescriptionClassificationError("Merged issues file contains invalid JSON")
        except Exception as e:
            raise DescriptionClassificationError(f"Error reading merged issues file: {e}")
        
        self.logger.info("Input validation successful")
    
    def _load_merged_issues(self) -> List[Dict[str, Any]]:
        """
        Load merged issues data
        
        Returns:
            List of merged issues
            
        Raises:
            DescriptionClassificationError: If loading fails
        """
        self.logger.info(f"Loading merged issues from: {self.merged_issues_file}")
        
        try:
            with open(self.merged_issues_file, 'r', encoding='utf-8') as f:
                merged_issues = json.load(f)
            
            self.logger.info(f"Loaded {len(merged_issues)} merged issues")
            return merged_issues
            
        except Exception as e:
            raise DescriptionClassificationError(f"Failed to load merged issues: {e}")
    
    def _process_single_issue(self, issue: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single issue to generate descriptions and classification
        
        Args:
            issue: Issue data dictionary
            
        Returns:
            Dictionary with issue metadata and generated content
            
        Raises:
            Exception: If processing fails
        """
        issue_id = issue.get('issueId', 'Unknown')
        project_id = issue.get('projectId', 'Unknown')
        
        self.logger.info(f"Processing issue {issue_id} from project {project_id}")
        
        try:
            # Generate descriptions
            short_description, long_description = self.description_model.generate_descriptions(issue)
            
            # Generate classification
            classification = self.classification_model.classify_issue(issue)
            
            # Prepare result
            result = {
                "projectId": project_id,
                "issueId": issue_id,
                "shortDescription": short_description,
                "longDescription": long_description,
                "issueClassification": classification
            }
            
            self.logger.info(f"Successfully processed issue {issue_id}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing issue {issue_id}: {e}")
            # Return partial result with error information
            return {
                "projectId": project_id,
                "issueId": issue_id,
                "shortDescription": f"Error generating description: {str(e)}",
                "longDescription": f"Error generating description: {str(e)}",
                "issueClassification": f"Error generating classification: {str(e)}",
                "processing_error": True
            }
    
    def _process_all_issues(self, merged_issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process all issues to generate descriptions and classifications
        
        Args:
            merged_issues: List of merged issues
            
        Returns:
            List of processed results
        """
        self.logger.info(f"Processing {len(merged_issues)} issues...")
        
        results = []
        successful_count = 0
        error_count = 0
        
        for i, issue in enumerate(merged_issues, 1):
            try:
                self.logger.info(f"Processing issue {i}/{len(merged_issues)}")
                
                result = self._process_single_issue(issue)
                results.append(result)
                
                if result.get('processing_error'):
                    error_count += 1
                else:
                    successful_count += 1
                
                # Log progress every 10 issues
                if i % 10 == 0:
                    self.logger.info(f"Progress: {i}/{len(merged_issues)} issues processed "
                                   f"(Success: {successful_count}, Errors: {error_count})")
                
            except Exception as e:
                self.logger.error(f"Critical error processing issue {i}: {e}")
                error_count += 1
                
                # Add error result to maintain consistency
                results.append({
                    "projectId": "Unknown",
                    "issueId": f"Issue_{i}",
                    "shortDescription": f"Critical error: {str(e)}",
                    "longDescription": f"Critical error: {str(e)}",
                    "issueClassification": f"Critical error: {str(e)}",
                    "processing_error": True
                })
        
        self.logger.info(f"Processing completed: {successful_count} successful, {error_count} errors")
        return results
    
    def _save_results(self, results: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Save processing results to output files
        
        Args:
            results: List of processing results
            
        Returns:
            Dictionary with output file paths
            
        Raises:
            DescriptionClassificationError: If saving fails
        """
        self.logger.info("Saving results...")
        
        try:
            # Create output directories
            Path(self.descriptions_output_file).parent.mkdir(parents=True, exist_ok=True)
            Path(self.classifications_output_file).parent.mkdir(parents=True, exist_ok=True)
            
            # Save descriptions
            descriptions_data = []
            classifications_data = []
            
            for result in results:
                # Description data
                descriptions_data.append({
                    "projectId": result["projectId"],
                    "issueId": result["issueId"],
                    "shortDescription": result["shortDescription"],
                    "longDescription": result["longDescription"]
                })
                
                # Classification data
                classifications_data.append({
                    "projectId": result["projectId"],
                    "issueId": result["issueId"],
                    "issueClassification": result["issueClassification"]
                })
            
            # Save descriptions file
            with open(self.descriptions_output_file, 'w', encoding='utf-8') as f:
                json.dump(descriptions_data, f, indent=2, ensure_ascii=False)
            
            # Save classifications file
            with open(self.classifications_output_file, 'w', encoding='utf-8') as f:
                json.dump(classifications_data, f, indent=2, ensure_ascii=False)
            
            # Also save combined results for reference
            combined_output_file = str(Path(self.descriptions_output_file).parent / "combined_descriptions_classifications.json")
            with open(combined_output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            output_files = {
                "descriptions_file": self.descriptions_output_file,
                "classifications_file": self.classifications_output_file,
                "combined_file": combined_output_file
            }
            
            self.logger.info(f"Results saved successfully:")
            self.logger.info(f"  - Descriptions: {self.descriptions_output_file}")
            self.logger.info(f"  - Classifications: {self.classifications_output_file}")
            self.logger.info(f"  - Combined: {combined_output_file}")
            
            return output_files
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            raise DescriptionClassificationError(f"Failed to save results: {e}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete description and classification process
        
        Returns:
            Dictionary containing execution results and output paths
            
        Raises:
            DescriptionClassificationError: If any step fails
        """
        start_time = datetime.now()
        self.logger.info("="*80)
        self.logger.info("STARTING PMG ISSUE AI PIPELINE - DESCRIPTIONS AND CLASSIFICATIONS")
        self.logger.info("="*80)
        
        try:
            # Step 1: Validate inputs
            self._validate_inputs()
            
            # Step 2: Load merged issues
            merged_issues = self._load_merged_issues()
            
            # Step 3: Process all issues
            results = self._process_all_issues(merged_issues)
            
            # Step 4: Save results
            output_files = self._save_results(results)
            
            # Calculate execution time
            execution_time = datetime.now() - start_time
            
            # Count successful and error results
            successful_count = len([r for r in results if not r.get('processing_error')])
            error_count = len([r for r in results if r.get('processing_error')])
            
            # Prepare results
            final_results = {
                "status": "success",
                "execution_time": str(execution_time),
                "total_issues": len(merged_issues),
                "successful_processed": successful_count,
                "errors": error_count,
                "output_files": output_files,
                "model_info": {
                    "description_model": "DescriptionModel",
                    "classification_model": "ClassificationModel",
                    "llm_api": self.settings.get('llm_api.url')
                }
            }
            
            self.logger.info("="*80)
            self.logger.info("DESCRIPTIONS AND CLASSIFICATIONS COMPLETED SUCCESSFULLY")
            self.logger.info(f"Total issues processed: {len(merged_issues)}")
            self.logger.info(f"Successful: {successful_count}")
            self.logger.info(f"Errors: {error_count}")
            self.logger.info(f"Execution time: {execution_time}")
            self.logger.info(f"Results stored in: {Path(self.descriptions_output_file).parent}")
            self.logger.info("="*80)
            
            return final_results
            
        except Exception as e:
            execution_time = datetime.now() - start_time
            error_msg = f"Description and classification generation failed after {execution_time}: {e}"
            self.logger.error(error_msg)
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            raise DescriptionClassificationError(error_msg)


def main():
    """
    Main function to run description and classification generation
    Can be called independently or as part of the pipeline
    """
    try:
        processor = IssueDescriptionClassifier()
        results = processor.run()
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())