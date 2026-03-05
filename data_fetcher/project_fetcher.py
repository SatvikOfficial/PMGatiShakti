"""
Project Fetcher for PMG API
Handles fetching project data from PMG API endpoints
"""

import logging
from typing import Dict, Any
from pathlib import Path
import time

from data_fetcher.api_client import PMGAPIClient, PMGAPIError
from data_fetcher.utils import save_json_data, ensure_directory_exists

logger = logging.getLogger(__name__)


class ProjectFetcher:
    """
    Fetcher for project data from PMG API
    """
    
    def __init__(self, api_client: PMGAPIClient, output_dir: str):
        """
        Initialize Project Fetcher
        
        Args:
            api_client: Initialized PMG API client
            output_dir: Directory to save fetched data
        """
        self.api_client = api_client
        self.output_dir = Path(output_dir)
        self.projects_endpoint = "/project/project/indiaAI/getProjectData"
        
        ensure_directory_exists(self.output_dir)
        logger.info("Project Fetcher initialized")
    
    def fetch_projects(self, save_to_file: bool = True, 
                      output_filename: str = "projects_data.json",
                      test_mode: bool = False,
                      allowed_project_ids: set | None = None) -> Dict[str, Any]:
        """
        Fetch all projects data from PMG API
        
        Args:
            save_to_file: Whether to save data to file
            output_filename: Name of output file
            
        Returns:
            Raw API response
        """
        logger.info("Starting projects data fetch from PMG API...")
        start_time = time.time()
        
        try:
            # Make API request to fetch projects
            response = self.api_client.post(self.projects_endpoint)

            # Optional filtering for test mode - filter by project_id
            if test_mode:
                allowed_projects = set(allowed_project_ids or [])
                def get_project_id(item: Dict[str, Any]):
                    for k in ("project_id", "projectId", "ProjectId", "ProjectID", "id", "Id", "ID"):
                        if isinstance(item, dict) and k in item:
                            return item[k]
                    return None
                
                records = response
                if isinstance(response, dict):
                    data = response.get("data")
                    records = data if isinstance(data, list) else []
                
                filtered = []
                for r in (records or []):
                    pid = get_project_id(r)
                    if not allowed_projects or pid in allowed_projects:
                        filtered.append(r)
                response = filtered
            
            fetch_time = time.time() - start_time
            logger.info(f"Successfully fetched projects data in {fetch_time:.2f} seconds")
            
            # Save to file if requested
            if save_to_file:
                output_path = self.output_dir / output_filename
                save_json_data(response, output_path)
                logger.info(f"Projects data saved to: {output_path}")
            
            return response
            
        except PMGAPIError as e:
            logger.error(f"Failed to fetch projects data: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error while fetching projects: {e}")
            raise PMGAPIError(f"Unexpected error: {e}")