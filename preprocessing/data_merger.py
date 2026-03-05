"""
PMG Data Merger - Production Preprocessing Module
Merges projects, issues, comments, and meeting decisions into issue-level records
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

from preprocessing.utils import load_json_file, save_json_file, ensure_directory_exists

logger = logging.getLogger(__name__)


class PMGDataMerger:
    """
    Merges PMG project, issue, comments, and meeting decision data 
    into unified issue-level records
    """
    
    def __init__(self, raw_data_dir: str, output_dir: str):
        """
        Initialize data merger
        
        Args:
            raw_data_dir: Directory containing raw JSON files
            output_dir: Directory to save merged output
        """
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir = Path(output_dir)
        ensure_directory_exists(self.output_dir)
        
        # Data containers
        self.projects_data = {}
        self.issues_data = {}
        self.comments_data = {}
        self.decisions_data = {}
        
        logger.info("PMG Data Merger initialized")
    
    def load_projects_data(self, filename: str) -> None:
        """Load and index project data by projectId"""
        logger.info(f"Loading projects data from {filename}")
        
        file_path = self.raw_data_dir / "projects" / filename
        data = load_json_file(file_path)
        
        # Extract projects from API response
        if isinstance(data, dict) and 'data' in data:
            projects = data['data'] if isinstance(data['data'], list) else [data['data']]
        elif isinstance(data, list):
            projects = data
        else:
            projects = [data]
        
        # Index by projectId
        for project in projects:
            project_id = str(project.get('projectId'))
            if project_id and project_id != 'None':
                self.projects_data[project_id] = project
        
        logger.info(f"Loaded {len(self.projects_data)} projects")
    
    def load_issues_data(self, filename: str) -> None:
        """Load and index issue data by projectId_issueId"""
        logger.info(f"Loading issues data from {filename}")
        
        file_path = self.raw_data_dir / "issues" / filename
        data = load_json_file(file_path)
        
        # Extract issues from API response
        if isinstance(data, dict) and 'data' in data:
            issues = data['data'] if isinstance(data['data'], list) else [data['data']]
        elif isinstance(data, list):
            issues = data
        else:
            issues = [data]
        
        # Index by projectId_issueId
        for issue in issues:
            project_id = str(issue.get('projectId', ''))
            issue_id = str(issue.get('issueId', ''))
            
            if project_id and issue_id and project_id != 'None' and issue_id != 'None':
                issue_key = f"{project_id}_{issue_id}"
                self.issues_data[issue_key] = issue
        
        logger.info(f"Loaded {len(self.issues_data)} issues")
    
    def load_comments_data(self, filename: str) -> None:
        """Load and index comments data by projectId_issueId"""
        logger.info(f"Loading comments data from {filename}")
        
        file_path = self.raw_data_dir / "comments" / filename
        data = load_json_file(file_path)
        
        # Handle paginated comments structure
        comments_records = []
        
        if isinstance(data, list):
            # List of paginated responses
            for page_response in data:
                if isinstance(page_response, dict) and 'data' in page_response:
                    page_data = page_response['data']
                    if 'content' in page_data:
                        comments_records.extend(page_data['content'])
                    elif isinstance(page_data, list):
                        comments_records.extend(page_data)
        elif isinstance(data, dict):
            # Single response
            if 'data' in data:
                if 'content' in data['data']:
                    comments_records = data['data']['content']
                elif isinstance(data['data'], list):
                    comments_records = data['data']
        
        # Index comments by projectId_issueId
        for comment_record in comments_records:
            project_id = str(comment_record.get('projectId', ''))
            issue_id = str(comment_record.get('issueId', ''))
            
            if project_id and issue_id and project_id != 'None' and issue_id != 'None':
                issue_key = f"{project_id}_{issue_id}"
                
                if issue_key not in self.comments_data:
                    self.comments_data[issue_key] = []
                
                # Add all comments for this issue
                comments = comment_record.get('comments', [])
                self.comments_data[issue_key].extend(comments)
        
        logger.info(f"Loaded comments for {len(self.comments_data)} issues")
    
    def load_decisions_data(self, filename: str) -> None:
        """Load and index meeting decisions data by projectId_issueId"""
        logger.info(f"Loading meeting decisions data from {filename}")
        
        file_path = self.raw_data_dir / "meetings" / filename
        data = load_json_file(file_path)
        
        # Extract decisions from API response
        if isinstance(data, dict) and 'data' in data:
            decisions_records = data['data'] if isinstance(data['data'], list) else [data['data']]
        elif isinstance(data, list):
            decisions_records = data
        else:
            decisions_records = [data]
        
        # Index decisions by projectId_issueId
        for decision_record in decisions_records:
            project_id = str(decision_record.get('projectId', ''))
            issue_id = str(decision_record.get('issueId', ''))
            
            if project_id and issue_id and project_id != 'None' and issue_id != 'None':
                issue_key = f"{project_id}_{issue_id}"
                
                if issue_key not in self.decisions_data:
                    self.decisions_data[issue_key] = []
                
                # Add all decisions for this issue
                decisions = decision_record.get('decisions', [])
                self.decisions_data[issue_key].extend(decisions)
        
        logger.info(f"Loaded decisions for {len(self.decisions_data)} issues")
    
    def create_merged_record(self, issue_key: str, issue_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create merged issue-level record with all related data"""
        project_id = str(issue_data.get('projectId', ''))
        
        # Start with issue data
        merged_record = issue_data.copy()
        
        # Add project data
        project_data = self.projects_data.get(project_id, {})
        for key, value in project_data.items():
            # Prefix project fields to avoid conflicts
            project_key = f"project_{key}" if key in merged_record else key
            merged_record[project_key] = value
        
        # Add comments
        comments = self.comments_data.get(issue_key, [])
        merged_record['comments'] = comments
        merged_record['comments_count'] = len(comments)
        
        # Add meeting decisions
        decisions = self.decisions_data.get(issue_key, [])
        merged_record['decisions'] = decisions
        merged_record['decisions_count'] = len(decisions)
        
        # Create combined text for downstream processing
        text_parts = []
        
        # Issue text
        for field in ['issueTitle', 'issueDescription']:
            if merged_record.get(field):
                text_parts.append(str(merged_record[field]))
        
        # Comments text
        for comment in comments:
            if comment.get('comment'):
                text_parts.append(str(comment['comment']))
        
        # Decisions text
        for decision in decisions:
            if decision.get('meetingDecision'):
                text_parts.append(str(decision['meetingDecision']))
        
        merged_record['combined_text'] = ' '.join(text_parts)
        merged_record['issue_key'] = issue_key
        merged_record['merged_at'] = datetime.now().isoformat()
        
        return merged_record
    
    def create_merged_dataset(self) -> List[Dict[str, Any]]:
        """Create the complete merged dataset"""
        logger.info("Creating merged issue-level dataset...")
        
        dataset = []
        
        for issue_key, issue_data in self.issues_data.items():
            try:
                merged_record = self.create_merged_record(issue_key, issue_data)
                dataset.append(merged_record)
            except Exception as e:
                logger.error(f"Error merging issue {issue_key}: {e}")
                continue
        
        logger.info(f"Created {len(dataset)} merged records")
        return dataset
    
    def get_merge_statistics(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about the merged dataset"""
        if not dataset:
            return {"total_records": 0}
        
        return {
            "total_records": len(dataset),
            "records_with_projects": sum(1 for r in dataset if any(k.startswith('project_') for k in r.keys())),
            "records_with_comments": sum(1 for r in dataset if r.get('comments_count', 0) > 0),
            "records_with_decisions": sum(1 for r in dataset if r.get('decisions_count', 0) > 0),
            "total_comments": sum(r.get('comments_count', 0) for r in dataset),
            "total_decisions": sum(r.get('decisions_count', 0) for r in dataset),
            "avg_comments_per_issue": sum(r.get('comments_count', 0) for r in dataset) / len(dataset),
            "avg_decisions_per_issue": sum(r.get('decisions_count', 0) for r in dataset) / len(dataset)
        }
    
    def merge_pmg_data(self, 
                      projects_file: str,
                      issues_file: str,
                      comments_file: str,
                      decisions_file: str,
                      output_filename: str = "merged_issues.json") -> List[Dict[str, Any]]:
        """
        Main method to merge all PMG data
        
        Args:
            projects_file: Projects JSON filename
            issues_file: Issues JSON filename  
            comments_file: Comments JSON filename
            decisions_file: Decisions JSON filename
            output_filename: Output filename
            
        Returns:
            Merged dataset
        """
        logger.info("Starting PMG data merge process...")
        
        # Load all data
        self.load_projects_data(projects_file)
        self.load_issues_data(issues_file)
        self.load_comments_data(comments_file)
        self.load_decisions_data(decisions_file)
        
        # Create merged dataset
        dataset = self.create_merged_dataset()
        
        # Save merged dataset
        output_path = self.output_dir / output_filename
        save_json_file(dataset, output_path)
        
        # Print statistics
        stats = self.get_merge_statistics(dataset)
        logger.info(f"Merge Statistics: {stats}")
        
        logger.info(f"Data merge completed! Output saved to: {output_path}")
        return dataset