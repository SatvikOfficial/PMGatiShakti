"""
Issue Fetcher for PMG API
Handles fetching issue data from PMG API endpoints
"""

import json
import logging
from typing import Dict, Any, Optional
from pathlib import Path
import time

from data_fetcher.api_client import PMGAPIClient, PMGAPIError
from data_fetcher.utils import save_json_data, ensure_directory_exists

logger = logging.getLogger(__name__)


class IssueFetcher:
    """
    Fetcher for issue data from PMG API
    """
    
    def __init__(self, api_client: PMGAPIClient, output_dir: str):
        """
        Initialize Issue Fetcher
        
        Args:
            api_client: Initialized PMG API client
            output_dir: Directory to save fetched data
        """
        self.api_client = api_client
        self.output_dir = Path(output_dir)
        self.issues_endpoint = "/project/issue/indiaAI/getIssueData"
        
        ensure_directory_exists(self.output_dir)
        logger.info("Issue Fetcher initialized")
    
    def fetch_issues(self, save_to_file: bool = True, 
                    output_filename: str = "issues_data.json",
                    test_mode: bool = False,
                    allowed_issue_ids: set | None = None,
                    max_issues: int | None = None) -> Dict[str, Any]:
        """
        Fetch all issues data from PMG API
        
        Args:
            save_to_file: Whether to save data to file
            output_filename: Name of output file
            
        Returns:
            Raw API response
        """
        logger.info("Starting issues data fetch from PMG API...")
        start_time = time.time()
        
        try:
            # Make API request to fetch issues
            response = self.api_client.post(self.issues_endpoint)

            # Optional filtering for test mode - filter by issue_id only
            if test_mode:
                # Convert test IDs to strings since API returns string IDs
                allowed_i = {str(iid) for iid in (allowed_issue_ids or [])}
                def get_issue_id(item: Dict[str, Any]):
                    # Look for issueId field (as seen in sample data)
                    if isinstance(item, dict) and "issueId" in item:
                        return str(item["issueId"])
                    return None
                
                # Issues data is directly an array: [{issueId:..}, {issueId:...}]
                if isinstance(response, list):
                    filtered = []
                    for r in response:
                        iid = get_issue_id(r)
                        if not allowed_i or iid in allowed_i:
                            filtered.append(r)
                    
                    if max_issues is not None and len(filtered) > max_issues:
                        import random
                        filtered = random.sample(filtered, max_issues)
                    response = filtered
            
            fetch_time = time.time() - start_time
            logger.info(f"Successfully fetched issues data in {fetch_time:.2f} seconds")
            
            # Save to file if requested
            if save_to_file:
                output_path = self.output_dir / output_filename
                save_json_data(response, output_path)
                logger.info(f"Issues data saved to: {output_path}")
            
            return response
            
        except PMGAPIError as e:
            logger.error(f"Failed to fetch issues data: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error while fetching issues: {e}")
            raise PMGAPIError(f"Unexpected error: {e}")