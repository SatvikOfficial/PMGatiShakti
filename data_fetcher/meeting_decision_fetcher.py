"""
Meeting Fetcher for PMG API
Handles fetching meeting decision data from PMG API endpoints
"""

import logging
from typing import Dict, Any
from pathlib import Path
import time

from data_fetcher.api_client import PMGAPIClient, PMGAPIError
from data_fetcher.utils import save_json_data, ensure_directory_exists

logger = logging.getLogger(__name__)


class MeetingFetcher:
    """
    Fetcher for meeting decision data from PMG API
    """
    
    def __init__(self, api_client: PMGAPIClient, output_dir: str):
        """
        Initialize Meeting Fetcher
        
        Args:
            api_client: Initialized PMG API client
            output_dir: Directory to save fetched data
        """
        self.api_client = api_client
        self.output_dir = Path(output_dir)
        self.meetings_endpoint = "/project/issue/indiaAI/getMeetingDecisionData"
        
        ensure_directory_exists(self.output_dir)
        logger.info("Meeting Fetcher initialized")
    
    def fetch_meeting_decisions(self, save_to_file: bool = True, 
                               output_filename: str = "meetings_data.json",
                               test_mode: bool = False,
                               allowed_issue_ids: set | None = None) -> Dict[str, Any]:
        """
        Fetch all meeting decision data from PMG API
        
        Args:
            save_to_file: Whether to save data to file
            output_filename: Name of output file
            
        Returns:
            Raw API response
        """
        logger.info("Starting meeting decisions data fetch from PMG API...")
        start_time = time.time()
        
        try:
            # Make API request to fetch meeting decisions
            response = self.api_client.post(self.meetings_endpoint)

            # Optional filtering for test mode - filter by issue_id only
            if test_mode:
                # Convert test IDs to strings since API returns string IDs
                allowed_i = {str(iid) for iid in (allowed_issue_ids or [])}
                def get_issue_id(item: Dict[str, Any]):
                    # Look for issueId field in meeting structure
                    if isinstance(item, dict) and "issueId" in item:
                        return str(item["issueId"])
                    return None
                
                # Meetings data structure: {status: true, data: [...]}
                if isinstance(response, dict) and response.get("status") == True:
                    data = response.get("data", [])
                    if isinstance(data, list):
                        filtered_data = []
                        for item in data:
                            iid = get_issue_id(item)
                            if not allowed_i or iid in allowed_i:
                                filtered_data.append(item)
                        
                        # Preserve original structure
                        response = response.copy()
                        response["data"] = filtered_data
            
            fetch_time = time.time() - start_time
            logger.info(f"Successfully fetched meeting decisions data in {fetch_time:.2f} seconds")
            
            # Save to file if requested
            if save_to_file:
                output_path = self.output_dir / output_filename
                save_json_data(response, output_path)
                logger.info(f"Meeting decisions data saved to: {output_path}")
            
            return response
            
        except PMGAPIError as e:
            logger.error(f"Failed to fetch meeting decisions data: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error while fetching meeting decisions: {e}")
            raise PMGAPIError(f"Unexpected error: {e}")