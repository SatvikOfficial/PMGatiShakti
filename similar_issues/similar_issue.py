"""
PMG Issue AI Pipeline - Similar Issues Generator
Finds similar issues for all issues and generates output with required fields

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
from sklearn.metrics.pairwise import cosine_similarity
import urllib3
import requests

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_settings
from embeddings.embedding_manager import EmbeddingManager

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)


class SimilarIssuesError(Exception):
    """Custom exception for similar issues errors"""
    pass


class SimilarIssuesModel:
    """
    Model for finding similar issues using embeddings and feature similarity
    Preserves all original logic from similar_issues_model.py
    """
    
    def __init__(self, embedding_manager, llm_config: Dict[str, Any] = None):
        """
        Initialize the similar issues model
        
        Args:
            embedding_manager: Instance of EmbeddingManager for embeddings
            llm_config: LLM API configuration
        """
        self.embedding_manager = embedding_manager
        
        # LLM API configuration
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
        
        # Feature groups for similarity analysis (same as original similar_issues_model.py)
        self.manual_features = [
            'feat_manual_issue_type',
            'feat_manual_stakeholder_complexity',
            'feat_manual_resolution_strategy', 
            'feat_manual_timeline_criticality',
            'feat_manual_geographic_scope',
            'feat_manual_bureaucratic_complexity',
            'feat_manual_environmental_impact',
            'feat_manual_financial_complexity',
            'feat_manual_seasonal_dependency',
            'feat_manual_public_sensitivity',
            'feat_manual_legal_risk',
            'feat_manual_tech_dependency',
            'feat_manual_infrastructure_type',
            'feat_manual_displacement_scale'
        ]
        
        self.clustering_features = [
            'feat_clustering_issue_pattern',
            'feat_clustering_root_cause',
            'feat_clustering_solution_approach',
            'feat_clustering_recurrence_pattern',
            'feat_clustering_stakeholder_pattern',
            'feat_clustering_communication_urgency',
            'feat_clustering_evolution_stage'
        ]

        self.time_features = [
            'feat_delay_time',
            'feat_diff_resolved_start',
            'feat_diff_tentative_start', 
            'feat_diff_hold_start',
            'feat_diff_today_hold',
            'feat_diff_today_pending_pmg',
            'feat_diff_today_pending_rm_rs',
            'feat_diff_today_tentative'
        ]
        
        self.traditional_categorical = [
            'feat_issue_category',
            'feat_sector',
            'feat_region',
            'feat_project_stage',
            'feat_responsible_authority'
        ]
        
        self.numerical_features = [
            'feat_project_cost',
            'feat_time_overrun_percent',
            'feat_delay_risk_score',
            'feat_urgency_score',
            'feat_stakeholder_complexity',
            'feat_physical_progress',
            'feat_financial_progress',
            'feat_delay_time',
            'feat_diff_resolved_start',
            'feat_diff_tentative_start', 
            'feat_diff_hold_start',
            'feat_diff_today_hold',
            'feat_diff_today_pending_pmg',
            'feat_diff_today_pending_rm_rs',
            'feat_diff_today_tentative'
        ]
        
        # Weights for different similarity components (same as original)
        self.similarity_weights = {
            'text_similarity': 0.3,
            'manual_features': 0.25,
            'clustering_features': 0.2,
            'time_features': 0.15,
            'numerical_features': 0.1
        }
        
        logger.info("SimilarIssuesModel initialized")
    
    def _call_llm_api(self, prompt: str) -> str:
        """Call LLM API for analysis (same as original)"""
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
    
    def _clean_llm_response(self, text: str) -> str:
        """Clean up LLM response text (same as original)"""
        import re
        
        # Remove markdown-style bold and italics
        cleaned_text = re.sub(r'(\*\*|__|\*)', '', text)
        
        # Remove numeric points formatting (e.g., 1., 2., 3.)
        cleaned_text = re.sub(r'(\d+\.)\s+', r'\1 ', cleaned_text)
        
        # Remove excessive spaces and newlines
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        # Replace multiple spaces with a single space
        cleaned_text = re.sub(r' {2,}', ' ', cleaned_text)
        
        # Normalize punctuation spacing
        cleaned_text = re.sub(r'\s+([.,:;!?])', r'\1', cleaned_text)
        
        return cleaned_text
    
    def calculate_feature_similarity(self, issue1: Dict[str, Any], issue2: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate similarity across different feature types
        Same logic as original similar_issues2.py
        """
        similarities = {}
        
        # 1. Manual features similarity (exact matches)
        manual_matches = 0
        manual_total = 0
        manual_details = []
        
        for feat in self.manual_features:
            val1 = issue1.get(feat)
            val2 = issue2.get(feat)
            if val1 is not None and val2 is not None and str(val1) != 'None' and str(val2) != 'None':
                manual_total += 1
                if val1 == val2:
                    manual_matches += 1
                    feat_name = feat.replace('feat_manual_', '').replace('_', ' ').title()
                    manual_details.append(f"Same {feat_name}: {val1}")
        
        similarities['manual_similarity'] = manual_matches / manual_total if manual_total > 0 else 0
        similarities['manual_matches'] = manual_details
        
        # 2. Clustering features similarity
        clustering_matches = 0
        clustering_total = 0
        clustering_details = []
        
        for feat in self.clustering_features:
            val1 = issue1.get(feat)
            val2 = issue2.get(feat)
            if val1 is not None and val2 is not None and str(val1) != 'None' and str(val2) != 'None':
                clustering_total += 1
                if val1 == val2:
                    clustering_matches += 1
                    feat_name = feat.replace('feat_clustering_', '').replace('_', ' ').title()
                    clustering_details.append(f"Same {feat_name}: {val1}")
        
        similarities['clustering_similarity'] = clustering_matches / clustering_total if clustering_total > 0 else 0
        similarities['clustering_matches'] = clustering_details
        
        # 3. Traditional categorical similarity
        traditional_matches = 0
        traditional_total = 0
        traditional_details = []
        
        for feat in self.traditional_categorical:
            val1 = issue1.get(feat)
            val2 = issue2.get(feat)
            if val1 is not None and val2 is not None and str(val1) != 'None' and str(val2) != 'None':
                traditional_total += 1
                if val1 == val2:
                    traditional_matches += 1
                    feat_name = feat.replace('feat_', '').replace('_', ' ').title()
                    traditional_details.append(f"Same {feat_name}: {val1}")
        
        similarities['traditional_similarity'] = traditional_matches / traditional_total if traditional_total > 0 else 0
        similarities['traditional_matches'] = traditional_details
        
        # 4. Numerical features similarity
        numerical_similarities = []
        numerical_details = []
        
        for feat in self.numerical_features:
            val1 = issue1.get(feat, 0)
            val2 = issue2.get(feat, 0)
            
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                if feat == 'feat_project_cost':
                    # Special handling for cost
                    if val1 > 0 and val2 > 0:
                        ratio = min(val1, val2) / max(val1, val2)
                        if ratio > 0.7:  # Within 30%
                            numerical_similarities.append(ratio)
                            numerical_details.append(f"Similar project cost ({val1:.0f} vs {val2:.0f} Cr)")
                else:
                    # Standard numerical similarity
                    if max(abs(val1), abs(val2)) > 0:
                        diff = abs(val1 - val2) / max(abs(val1), abs(val2), 1)
                        similarity = max(0, 1 - diff)
                        if similarity > 0.8:  # High similarity threshold
                            numerical_similarities.append(similarity)
                            if feat == 'feat_time_overrun_percent':
                                numerical_details.append(f"Similar delay levels ({val1:.0f}% vs {val2:.0f}%)")
                            elif feat == 'feat_physical_progress':
                                numerical_details.append(f"Similar progress ({val1:.0f}% vs {val2:.0f}%)")
        
        similarities['numerical_similarity'] = np.mean(numerical_similarities) if numerical_similarities else 0
        similarities['numerical_matches'] = numerical_details

        # 5. Time features similarity
        time_similarities = []
        time_details = []

        for feat in self.time_features:
            val1 = issue1.get(feat, 0)
            val2 = issue2.get(feat, 0)
            
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)) and val1 is not None and val2 is not None:
                if val1 > 0 and val2 > 0:  # Both have valid time values
                    if feat in ['feat_diff_resolved_start', 'feat_delay_time']:
                        # For resolution times, closer values are more similar
                        diff = abs(val1 - val2)
                        max_val = max(val1, val2)
                        if max_val > 0:
                            similarity = max(0, 1 - (diff / max_val))
                            if similarity > 0.7:
                                time_similarities.append(similarity)
                                time_details.append(f"Similar resolution time ({val1:.0f} vs {val2:.0f} days)")
                    
                    elif 'today' in feat:
                        # For current status times, exact matches or close values
                        if abs(val1 - val2) <= 7:  # Within a week
                            time_similarities.append(0.9)
                            time_details.append(f"Similar current status timing")

        similarities['time_similarity'] = np.mean(time_similarities) if time_similarities else 0
        similarities['time_matches'] = time_details



        # 6. Combined feature similarity score
        combined_score = (
            similarities['manual_similarity'] * 0.35 +
            similarities['clustering_similarity'] * 0.15 +
            similarities['time_similarity'] * 0.4 +
            similarities['traditional_similarity'] * 0.05 +
            similarities['numerical_similarity'] * 0.05
        )
        
        similarities['combined_feature_score'] = combined_score
        
        return similarities
    
    def generate_llm_similarity_analysis(self, query_issue: Dict[str, Any], similar_issue: Dict[str, Any], 
                                       feature_similarities: Dict[str, Any]) -> str:
        """Generate LLM-based similarity reasoning (same as original)"""
        
        # Prepare context for LLM
        prompt = f"""Analyze why these two Gati Shakti infrastructure issues are similar and provide reasoning:

QUERY ISSUE:
Title: {query_issue.get('issueTitle', 'N/A')}
Description: {query_issue.get('issueDescription', 'N/A')[:300]}...
Issue Type: {query_issue.get('feat_manual_issue_type', 'N/A')}
Root Cause: {query_issue.get('feat_clustering_root_cause', 'N/A')}
Resolution Strategy: {query_issue.get('feat_manual_resolution_strategy', 'N/A')}
Sector: {query_issue.get('feat_sector', 'N/A')}
Timeline Criticality: {query_issue.get('feat_manual_timeline_criticality', 'N/A')}

SIMILAR ISSUE:
Title: {similar_issue.get('issueTitle', 'N/A')}
Description: {similar_issue.get('issueDescription', 'N/A')[:300]}...
Issue Type: {similar_issue.get('feat_manual_issue_type', 'N/A')}
Root Cause: {similar_issue.get('feat_clustering_root_cause', 'N/A')}
Resolution Strategy: {similar_issue.get('feat_manual_resolution_strategy', 'N/A')}
Sector: {similar_issue.get('feat_sector', 'N/A')}
Timeline Criticality: {similar_issue.get('feat_manual_timeline_criticality', 'N/A')}

FEATURE MATCHES:
Manual Feature Matches: {len(feature_similarities.get('manual_matches', []))}
Clustering Pattern Matches: {len(feature_similarities.get('clustering_matches', []))}
Traditional Category Matches: {len(feature_similarities.get('traditional_matches', []))}

Analyze the similarity and provide:
1. Primary similarity reasons (top 3)
2. Common patterns between the issues
3. Potential solution approaches that could work for both
4. Risk factors common to both issues

Keep response concise (under 200 words) and focus on actionable insights."""

        try:
            response = self._call_llm_api(prompt)
            return response.strip()
        except Exception as e:
            logger.error(f"LLM analysis failed: {e}")
            return f"LLM analysis failed. Feature similarity score: {feature_similarities.get('combined_feature_score', 0):.3f}"
    
    def find_similar_issues(self, query_issue: Dict[str, Any], k: int = 3) -> List[Dict[str, Any]]:
        """
        Find similar issues for a given issue
        Same logic as original similar_issues_model.py
        """
        logger.info(f"Finding {k} similar issues...")
        
        try:
            # Get all issues and embeddings from the loaded database
            all_issues = self.embedding_manager.get_database_issues()
            all_embeddings = self.embedding_manager.get_database_embeddings()
            
            if not all_issues or all_embeddings is None:
                logger.error("Database or embeddings not loaded")
                return []
            
            # Create embedding for query issue
            query_embedding = self.embedding_manager.create_single_issue_embedding(query_issue)
            query_embedding = query_embedding.reshape(1, -1)
            
            # Calculate text similarity with all issues
            text_similarities = cosine_similarity(query_embedding, all_embeddings).flatten()
            
            # Get candidate indices (exclude same project)
            query_project_id = query_issue.get('projectId', '')
            candidate_indices = [
                i for i in range(len(all_issues)) 
                if all_issues[i].get('projectId', '') != query_project_id
            ]
            
            # Calculate comprehensive similarity scores
            similarity_results = []
            
            for idx in candidate_indices:
                candidate_issue = all_issues[idx]
                
                # Text similarity
                text_sim = text_similarities[idx]
                
                # Feature similarities
                feature_sims = self.calculate_feature_similarity(query_issue, candidate_issue)
                
                # Combined similarity score
                combined_score = (
                    text_sim * self.similarity_weights['text_similarity'] +
                    feature_sims['manual_similarity'] * self.similarity_weights['manual_features'] +
                    feature_sims['clustering_similarity'] * self.similarity_weights['clustering_features'] +
                    feature_sims['time_similarity'] * self.similarity_weights['time_features'] +
                    feature_sims['numerical_similarity'] * self.similarity_weights['numerical_features']
                )

                # Compile all match details
                all_matches = []
                all_matches.extend(feature_sims.get('manual_matches', []))
                all_matches.extend(feature_sims.get('clustering_matches', []))
                all_matches.extend(feature_sims.get('time_matches', []))
                all_matches.extend(feature_sims.get('traditional_matches', []))
                all_matches.extend(feature_sims.get('numerical_matches', []))
                
                similarity_results.append({
                    'issue_idx': idx,
                    'issue': candidate_issue,
                    'text_similarity': float(text_sim),
                    'feature_similarity': feature_sims['combined_feature_score'],
                    'combined_similarity': float(combined_score),
                    'similarity_details': feature_sims,
                    'match_reasons': all_matches
                })
            
            # Sort by combined similarity
            similarity_results.sort(key=lambda x: x['combined_similarity'], reverse=True)
            
            # Get top k results
            top_similar = similarity_results[:k]
            
            # Generate LLM analysis for top results
            for result in top_similar:
                result['llm_analysis'] = self.generate_llm_similarity_analysis(
                    query_issue, result['issue'], result['similarity_details']
                )
            
            # Format results for API response
            formatted_results = []
            for sim in top_similar:
                formatted_result = {
                    "issue_key": sim['issue'].get('issue_key', 'unknown'),
                    "title": sim['issue'].get('issueTitle', 'No title'),
                    "sector": sim['issue'].get('feat_sector', 'Unknown'),
                    "issue_category": sim['issue'].get('feat_issue_category', 'Unknown'),
                    "similarity_score": sim['combined_similarity'],
                    "similarity_reasons": sim['match_reasons'],
                    "llm_analysis": self._clean_llm_response(sim['llm_analysis']),
                    "manual_issue_type": sim['issue'].get('feat_manual_issue_type', 'Unknown'),
                    "resolution_strategy": sim['issue'].get('feat_manual_resolution_strategy', 'Unknown'),
                    "delay_time": sim['issue'].get('feat_delay_time'),
                    "resolution_time_days": sim['issue'].get('feat_diff_resolved_start'),
                    "current_status_days": sim['issue'].get('feat_diff_today_pending_pmg')
                }
                formatted_results.append(formatted_result)
            
            logger.info(f"Found {len(formatted_results)} similar issues")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error finding similar issues: {e}")
            return []


class SimilarIssuesGenerator:
    """
    Main class for generating similar issues for all issues
    Processes feature engineered data and outputs results with required fields
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the similar issues generator
        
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
        
        # Initialize embedding manager
        self.embedding_manager = EmbeddingManager(
            model_name=embeddings_config.get('model_name', 'all-MiniLM-L6-v2'),
            embeddings_dir=self.settings.get('data_paths.embeddings_dir'),
            cache_enabled=embeddings_config.get('cache_enabled', True)
        )
        
        # Initialize similar issues model
        self.similar_issues_model = SimilarIssuesModel(self.embedding_manager, llm_config)
        
        # Data paths
        self.all_issues_features_file = self.settings.get('data_paths.all_issues_features_file')
        self.similar_issues_output_file = self.settings.get('data_paths.similar_issues_file')
        
        # Load resolved issues database for similarity search
        self.resolved_database_file = os.path.join(
            self.settings.get('data_paths.embeddings_dir'),
            "resolved_issues_database.json"
        )
        
        self.logger.info("SimilarIssuesGenerator initialized successfully")
    
    def _setup_logging(self) -> None:
        """Setup logging configuration"""
        log_config = self.settings.get_logging_config()
        log_dir = log_config.get('logs_path', 'logs/')
        
        # Create logs directory
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup file handler
        log_file = Path(log_dir) / "similar_issue.log"
        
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
            SimilarIssuesError: If required inputs are missing
        """
        self.logger.info("Validating input requirements...")
        
        # Check if all issues features file exists
        if not os.path.exists(self.all_issues_features_file):
            raise SimilarIssuesError(
                f"All issues features file not found: {self.all_issues_features_file}. "
                "Please run feature engineering stage first."
            )
        
        # Check if resolved issues database exists (for similarity search)
        if not os.path.exists(self.resolved_database_file):
            raise SimilarIssuesError(
                f"Resolved issues database not found: {self.resolved_database_file}. "
                "Please run embeddings generation stage first."
            )
        
        # Validate files are not empty
        try:
            with open(self.all_issues_features_file, 'r', encoding='utf-8') as f:
                all_issues_data = json.load(f)
                if not all_issues_data:
                    raise SimilarIssuesError("All issues features file is empty")
                
                self.logger.info(f"Found {len(all_issues_data)} issues for processing")
                
        except json.JSONDecodeError:
            raise SimilarIssuesError("All issues features file contains invalid JSON")
        except Exception as e:
            raise SimilarIssuesError(f"Error reading all issues features file: {e}")
        
        self.logger.info("Input validation successful")
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """
        Load all issues data
        
        Returns:
            List of all issues with features
            
        Raises:
            SimilarIssuesError: If loading fails
        """
        self.logger.info(f"Loading all issues from: {self.all_issues_features_file}")
        
        try:
            with open(self.all_issues_features_file, 'r', encoding='utf-8') as f:
                all_issues = json.load(f)
            
            self.logger.info(f"Loaded {len(all_issues)} issues")
            return all_issues
            
        except Exception as e:
            raise SimilarIssuesError(f"Failed to load all issues: {e}")
    
    def _process_single_issue(self, issue: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single issue to find similar issues
        
        Args:
            issue: Issue data dictionary
            
        Returns:
            Dictionary with issue metadata and similar issues data
        """
        issue_id = issue.get('issueId', 'Unknown')
        project_id = issue.get('projectId', 'Unknown')
        
        self.logger.info(f"Processing issue {issue_id} from project {project_id}")
        
        try:
            # Find similar issues
            similar_issues = self.similar_issues_model.find_similar_issues(issue, k=3)
            
            # Prepare result with exact required fields
            result = {
                "projectId": project_id,
                "issueId": issue_id
            }
            
            # Process top 3 similar issues
            for i, similar_issue in enumerate(similar_issues[:3], 1):
                # Extract project ID and issue ID from issue_key (format: projectId_issueId)
                issue_key = similar_issue.get('issue_key', '')
                similar_project_id = ''
                similar_issue_id = ''
                if '_' in issue_key:
                    parts = issue_key.split('_', 1)  # Split only on first underscore
                    similar_project_id = parts[0]
                    similar_issue_id = parts[1]
                
                # Find the full issue data from resolved database to get dates and resolution time
                all_resolved_issues = self.embedding_manager.get_database_issues()
                start_date = ''
                resolution_time = ''
                
                for resolved_issue in all_resolved_issues:
                    if resolved_issue.get('issue_key') == issue_key:
                        start_date = resolved_issue.get('issueCreationDate', '')
                        resolution_time = resolved_issue.get('resolutionDays', 
                                        resolved_issue.get('feat_diff_resolved_start', 
                                        resolved_issue.get('resolution_time_days', '')))
                        break
                
                # Set similar issue fields
                result[f"similarIssue{i}ProjectId"] = similar_project_id
                result[f"similarIssue{i}IssueId"] = similar_issue_id
                result[f"similarIssue{i}Name"] = similar_issue.get('title', '')
                result[f"similarIssue{i}StartDate"] = start_date
                result[f"similarIssue{i}ResolutionTime"] = str(resolution_time) if resolution_time else ''
                result[f"similarIssue{i}SimilarityScore"] = similar_issue.get('similarity_score', 0)
            
            # Fill empty values for missing similar issues
            for i in range(len(similar_issues) + 1, 4):
                result[f"similarIssue{i}ProjectId"] = ''
                result[f"similarIssue{i}IssueId"] = ''
                result[f"similarIssue{i}Name"] = ''
                result[f"similarIssue{i}StartDate"] = ''
                result[f"similarIssue{i}ResolutionTime"] = ''
                result[f"similarIssue{i}SimilarityScore"] = 0
            
            self.logger.info(f"Successfully processed issue {issue_id}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing issue {issue_id}: {e}")
            # Return partial result with error information
            result = {
                "projectId": project_id,
                "issueId": issue_id,
                "processing_error": True
            }
            
            # Fill empty values for all similar issues
            for i in range(1, 4):
                result[f"similarIssue{i}ProjectId"] = ''
                result[f"similarIssue{i}IssueId"] = ''
                result[f"similarIssue{i}Name"] = f'Error finding similar issues: {str(e)}'
                result[f"similarIssue{i}StartDate"] = ''
                result[f"similarIssue{i}ResolutionTime"] = ''
                result[f"similarIssue{i}SimilarityScore"] = 0
            
            return result
    

    def _process_all_issues(self, all_issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process all issues to find similar issues using parallel processing
        
        Args:
            all_issues: List of all issues
            
        Returns:
            List of processed results
        """
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import threading
        
        self.logger.info(f"Processing {len(all_issues)} issues using parallel processing...")
        
        # Determine optimal number of workers (use all available cores)
        max_workers = mp.cpu_count()
        self.logger.info(f"Using {max_workers} parallel workers")
        
        results = [None] * len(all_issues)  # Pre-allocate to maintain order
        successful_count = 0
        error_count = 0
        
        # Thread-safe counters
        count_lock = threading.Lock()
        
        def update_counters(success=True):
            nonlocal successful_count, error_count
            with count_lock:
                if success:
                    successful_count += 1
                else:
                    error_count += 1
        
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_index = {
                    executor.submit(self._process_single_issue, issue): i 
                    for i, issue in enumerate(all_issues)
                }
                
                processed_count = 0
                
                # Collect results as they complete
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    processed_count += 1
                    
                    try:
                        result = future.result()
                        results[index] = result
                        
                        if result.get('processing_error'):
                            update_counters(success=False)
                        else:
                            update_counters(success=True)
                    
                    except Exception as e:
                        self.logger.error(f"Critical error processing issue {index + 1}: {e}")
                        update_counters(success=False)
                        
                        # Add error result to maintain consistency
                        results[index] = {
                            "projectId": "Unknown",
                            "issueId": f"Issue_{index + 1}",
                            "processing_error": True,
                            "similarIssue1ProjectId": '',
                            "similarIssue1IssueId": '',
                            "similarIssue1Name": f'Critical error: {str(e)}',
                            "similarIssue1StartDate": '',
                            "similarIssue1ResolutionTime": '',
                            "similarIssue1SimilarityScore": 0,
                            "similarIssue2ProjectId": '',
                            "similarIssue2IssueId": '',
                            "similarIssue2Name": '',
                            "similarIssue2StartDate": '',
                            "similarIssue2ResolutionTime": '',
                            "similarIssue2SimilarityScore": 0,
                            "similarIssue3ProjectId": '',
                            "similarIssue3IssueId": '',
                            "similarIssue3Name": '',
                            "similarIssue3StartDate": '',
                            "similarIssue3ResolutionTime": '',
                            "similarIssue3SimilarityScore": 0
                        }
                    
                    # Log progress every 10 completed tasks
                    if processed_count % 10 == 0:
                        self.logger.info(f"Progress: {processed_count}/{len(all_issues)} issues processed "
                                    f"(Success: {successful_count}, Errors: {error_count})")
        
        except Exception as e:
            self.logger.error(f"Error in parallel processing: {e}")
            # Fallback to sequential processing if parallel fails
            self.logger.warning("Falling back to sequential processing...")
            return self._process_all_issues_sequential(all_issues)
        
        self.logger.info(f"Parallel processing completed: {successful_count} successful, {error_count} errors")
        return results
    # def _process_all_issues(self, all_issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    #     """
    #     Process all issues to find similar issues
        
    #     Args:
    #         all_issues: List of all issues
            
    #     Returns:
    #         List of processed results
    #     """
    #     self.logger.info(f"Processing {len(all_issues)} issues...")
        
    #     results = []
    #     successful_count = 0
    #     error_count = 0
        
    #     for i, issue in enumerate(all_issues, 1):
    #         try:
    #             self.logger.info(f"Processing issue {i}/{len(all_issues)}")
                
    #             result = self._process_single_issue(issue)
    #             results.append(result)
                
    #             if result.get('processing_error'):
    #                 error_count += 1
    #             else:
    #                 successful_count += 1
                
    #             # Log progress every 10 issues
    #             if i % 10 == 0:
    #                 self.logger.info(f"Progress: {i}/{len(all_issues)} issues processed "
    #                                f"(Success: {successful_count}, Errors: {error_count})")
                
    #         except Exception as e:
    #             self.logger.error(f"Critical error processing issue {i}: {e}")
    #             error_count += 1
                
    #             # Add error result to maintain consistency
    #             results.append({
    #                 "projectId": "Unknown",
    #                 "issueId": f"Issue_{i}",
    #                 "processing_error": True,
    #                 "similarIssue1ProjectId": '',
    #                 "similarIssue1IssueId": '',
    #                 "similarIssue1Name": f'Critical error: {str(e)}',
    #                 "similarIssue1StartDate": '',
    #                 "similarIssue1ResolutionTime": '',
    #                 "similarIssue1SimilarityScore": 0,
    #                 "similarIssue2ProjectId": '',
    #                 "similarIssue2IssueId": '',
    #                 "similarIssue2Name": '',
    #                 "similarIssue2StartDate": '',
    #                 "similarIssue2ResolutionTime": '',
    #                 "similarIssue2SimilarityScore": 0,
    #                 "similarIssue3ProjectId": '',
    #                 "similarIssue3IssueId": '',
    #                 "similarIssue3Name": '',
    #                 "similarIssue3StartDate": '',
    #                 "similarIssue3ResolutionTime": '',
    #                 "similarIssue3SimilarityScore": 0
    #             })
        
    #     self.logger.info(f"Processing completed: {successful_count} successful, {error_count} errors")
    #     return results
    
    def _save_results(self, results: List[Dict[str, Any]]) -> str:
        """
        Save processing results to output file
        
        Args:
            results: List of processing results
            
        Returns:
            Path to output file
            
        Raises:
            SimilarIssuesError: If saving fails
        """
        self.logger.info("Saving results...")
        
        try:
            # Create output directory
            Path(self.similar_issues_output_file).parent.mkdir(parents=True, exist_ok=True)
            
            # Save results
            with open(self.similar_issues_output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Results saved successfully to: {self.similar_issues_output_file}")
            return self.similar_issues_output_file
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            raise SimilarIssuesError(f"Failed to save results: {e}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete similar issues generation process
        
        Returns:
            Dictionary containing execution results and output paths
            
        Raises:
            SimilarIssuesError: If any step fails
        """
        start_time = datetime.now()
        self.logger.info("="*80)
        self.logger.info("STARTING PMG ISSUE AI PIPELINE - SIMILAR ISSUES GENERATION")
        self.logger.info("="*80)
        
        try:
            # Step 1: Validate inputs
            self._validate_inputs()
            
            # Step 2: Load resolved issues database for similarity search
            self.logger.info("Loading resolved issues database for similarity search...")
            database_loaded = self.embedding_manager.load_database_and_embeddings(self.resolved_database_file)
            if not database_loaded:
                raise SimilarIssuesError("Failed to load resolved issues database for similarity search")
            
            # Step 3: Load all issues data
            all_issues = self._load_data()
            
            # Step 4: Process all issues
            results = self._process_all_issues(all_issues)
            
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
                "total_issues": len(all_issues),
                "successful_processed": successful_count,
                "errors": error_count,
                "output_file": output_file,
                "database_info": {
                    "resolved_issues_count": len(self.embedding_manager.get_database_issues()),
                    "embedding_model": self.embedding_manager.model_name
                }
            }
            
            self.logger.info("="*80)
            self.logger.info("SIMILAR ISSUES GENERATION COMPLETED SUCCESSFULLY")
            self.logger.info(f"Total issues processed: {len(all_issues)}")
            self.logger.info(f"Successful: {successful_count}")
            self.logger.info(f"Errors: {error_count}")
            self.logger.info(f"Execution time: {execution_time}")
            self.logger.info(f"Results stored in: {output_file}")
            self.logger.info("="*80)
            
            return final_results
            
        except Exception as e:
            execution_time = datetime.now() - start_time
            error_msg = f"Similar issues generation failed after {execution_time}: {e}"
            self.logger.error(error_msg)
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            raise SimilarIssuesError(error_msg)


def main():
    """
    Main function to run similar issues generation
    Can be called independently or as part of the pipeline
    """
    try:
        generator = SimilarIssuesGenerator()
        results = generator.run()
        
        print("\nSimilar Issues Generation Results:")
        print("="*50)
        print(f"Status: {results['status']}")
        print(f"Total Issues: {results['total_issues']}")
        print(f"Successful: {results['successful_processed']}")
        print(f"Errors: {results['errors']}")
        print(f"Execution Time: {results['execution_time']}")
        print(f"Output File: {results['output_file']}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())