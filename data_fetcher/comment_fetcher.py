"""
Comment Fetcher for PMG API
Handles fetching comment data from PMG API endpoints with pagination support
"""

import logging
from typing import Dict, Any, List
from pathlib import Path
import time

from data_fetcher.api_client import PMGAPIClient, PMGAPIError
from .utils import save_json_data, ensure_directory_exists

logger = logging.getLogger(__name__)


class CommentFetcher:
    """
    Fetcher for comment data from PMG API with pagination support
    """
    
    def __init__(self, api_client: PMGAPIClient, output_dir: str):
        """
        Initialize Comment Fetcher
        
        Args:
            api_client: Initialized PMG API client
            output_dir: Directory to save fetched data
        """
        self.api_client = api_client
        self.output_dir = Path(output_dir)
        self.comments_endpoint = "/project/issue/indiaAI/getCommentData"
        self.comments_paginated_endpoint = "/project/issue/indiaAI/getCommentDataWithPage"
        self.page_size = 2000  # Fixed page size
        self.max_pages = None  # No limit
        
        ensure_directory_exists(self.output_dir)
        logger.info("Comment Fetcher initialized")
    
    def fetch_comments(self, use_pagination: bool = True, save_to_file: bool = True, 
                      output_filename: str = "comments_data.json",
                      test_mode: bool = False,
                      allowed_issue_ids: set | None = None) -> List[Dict[str, Any]]:
        """
        Fetch all comments data from PMG API
        
        Args:
            use_pagination: Whether to use paginated endpoint
            save_to_file: Whether to save data to file
            output_filename: Name of output file
            
        Returns:
            List of raw API responses
        """
        logger.info("Starting comments data fetch from PMG API...")
        start_time = time.time()
        
        try:
            if use_pagination:
                comments_data = self._fetch_comments_paginated()
            else:
                comments_data = self._fetch_comments_simple()
            
            # Optional filtering for test mode - filter by issue_id only
            if test_mode:
                # Convert test IDs to strings since API returns string IDs
                allowed_i = {str(iid) for iid in (allowed_issue_ids or [])}
                def get_issue_id(item: Dict[str, Any]):
                    # Look for issueId field in comment structure
                    if isinstance(item, dict) and "issueId" in item:
                        return str(item["issueId"])
                    return None
                
                # Comments data structure: [{status: true, data: {content: [...]}}]
                if isinstance(comments_data, list):
                    filtered_pages = []
                    for page in comments_data:
                        if isinstance(page, dict) and page.get("status") == True:
                            data = page.get("data", {})
                            if isinstance(data, dict):
                                content = data.get("content", [])
                                if isinstance(content, list):
                                    # Filter content by issueId
                                    filtered_content = []
                                    for item in content:
                                        iid = get_issue_id(item)
                                        if not allowed_i or iid in allowed_i:
                                            filtered_content.append(item)
                                    
                                    # Only include page if it has filtered content
                                    if filtered_content:
                                        filtered_page = page.copy()
                                        filtered_page["data"] = data.copy()
                                        filtered_page["data"]["content"] = filtered_content
                                        filtered_pages.append(filtered_page)
                    comments_data = filtered_pages

            fetch_time = time.time() - start_time
            logger.info(f"Successfully fetched comments data in {fetch_time:.2f} seconds")
            
            # Save to file if requested
            if save_to_file:
                output_path = self.output_dir / output_filename
                save_json_data(comments_data, output_path)
                logger.info(f"Comments data saved to: {output_path}")
            
            return comments_data
            
        except PMGAPIError as e:
            logger.error(f"Failed to fetch comments data: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error while fetching comments: {e}")
            raise PMGAPIError(f"Unexpected error: {e}")
    
    def _fetch_comments_simple(self) -> Dict[str, Any]:
        """
        Fetch comments using simple non-paginated endpoint
        
        Returns:
            Raw API response
        """
        logger.info("Fetching comments using simple endpoint...")
        return self.api_client.post(self.comments_endpoint)
    
    def _fetch_comments_paginated(self) -> List[Dict[str, Any]]:
        """
        Fetch comments using paginated endpoint
        
        Returns:
            List of raw API responses from each page
        """
        logger.info("Fetching comments using paginated endpoint...")
        
        all_responses = []
        page = 1
        
        while True:  # No page limit
            logger.info(f"Fetching page {page} (size: {self.page_size})")
            
            # Construct paginated URL
            paginated_url = f"{self.comments_paginated_endpoint}?size={self.page_size}&page={page}"
            
            try:
                response = self.api_client.post(paginated_url)
                all_responses.append(response)
                
                # Check if this is the last page (basic check)
                if isinstance(response, dict):
                    data = response.get('data', {})
                    if isinstance(data, dict):
                        if page >= data.get('totalPages', 5) or page >= response.get('totalPages', 5) or page >= 5:
                            logger.info(f"Reached last page ({page})")
                            break
                
                page += 1
                
            except PMGAPIError as e:
                logger.error(f"Error fetching page {page}: {e}")
                if "not found" in str(e).lower():
                    break
                page += 1
        
        logger.info(f"Completed pagination: {len(all_responses)} pages fetched")
        return all_responses