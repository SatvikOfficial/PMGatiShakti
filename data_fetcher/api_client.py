"""
PMG API Client for authentication and base API functionality
Handles authentication, session management, and common API operations
"""

import requests
import json
import logging
from typing import Dict, Any, Optional
import urllib3

# Disable SSL warnings for PMG API
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)


class PMGAPIError(Exception):
    """Custom exception for PMG API related errors"""
    pass


class PMGAPIClient:
    """
    PMG API client for handling authentication and base API operations
    """
    
    def __init__(self, base_url: str, username: str, password: str, 
                 max_retries: int = 5, verify_ssl: bool = False):
        """
        Initialize PMG API client
        
        Args:
            base_url: Base URL for PMG API
            username: API username
            password: API password
            max_retries: Maximum number of retry attempts
            verify_ssl: Whether to verify SSL certificates
        """
        self.base_url = base_url.rstrip('/')
        self.username = username
        self.password = password
        self.max_retries = max_retries
        self.verify_ssl = verify_ssl
        
        # Session management
        self.session = requests.Session()
        self.bearer_token = None
        
        # Set common headers
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
        
        logger.info("PMG API Client initialized")
    
    def authenticate(self) -> str:
        """
        Authenticate with PMG API and get bearer token
        
        Returns:
            Bearer token for API requests
            
        Raises:
            PMGAPIError: If authentication fails
        """
        auth_url = f"{self.base_url}/auth/login"
        
        try:
            logger.info("Authenticating with PMG API...")
            
            # Use Basic Auth instead of JSON payload
            from requests.auth import HTTPBasicAuth
            
            response = self.session.post(
                auth_url,
                auth=HTTPBasicAuth(self.username, self.password),
                verify=self.verify_ssl
            )
            
            response.raise_for_status()
            
            # Extract token from response
            auth_data = response.json()
            
            # Token extraction logic based on PMG API response structure
            if 'token' in auth_data:
                self.bearer_token = auth_data['token']
            elif 'access_token' in auth_data:
                self.bearer_token = auth_data['access_token']
            elif 'data' in auth_data:
                data = auth_data['data']
                # Check for jwtToken structure
                if 'jwtToken' in data and 'accessToken' in data['jwtToken']:
                    self.bearer_token = data['jwtToken']['accessToken']
                elif 'token' in data:
                    self.bearer_token = data['token']
                else:
                    raise PMGAPIError("Could not extract bearer token from authentication response")
            else:
                # If token is in headers (common pattern)
                auth_header = response.headers.get('Authorization')
                if auth_header and auth_header.startswith('Bearer '):
                    self.bearer_token = auth_header.split(' ')[1]
                else:
                    raise PMGAPIError("Could not extract bearer token from authentication response")
            
            # Update session headers with bearer token
            self.session.headers.update({
                'Authorization': f'Bearer {self.bearer_token}'
            })
            
            logger.info("PMG API authentication successful")
            return self.bearer_token
            
        except requests.RequestException as e:
            error_msg = f"PMG API authentication failed: {e}"
            logger.error(error_msg)
            raise PMGAPIError(error_msg)
        except (KeyError, json.JSONDecodeError) as e:
            error_msg = f"Failed to parse authentication response: {e}"
            logger.error(error_msg)
            raise PMGAPIError(error_msg)
    
    def make_request(self, method: str, endpoint: str, 
                    params: Optional[Dict[str, Any]] = None,
                    data: Optional[Dict[str, Any]] = None,
                    headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Make authenticated request to PMG API
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint (with or without leading slash)
            params: Query parameters
            data: Request body data
            headers: Additional headers
            
        Returns:
            API response data
            
        Raises:
            PMGAPIError: If request fails
        """
        # Ensure we have a valid token
        if not self.bearer_token:
            self.authenticate()
        
        # Construct full URL
        endpoint = endpoint.lstrip('/')
        url = f"{self.base_url}/{endpoint}"
        
        # Prepare headers
        request_headers = self.session.headers.copy()
        if headers:
            request_headers.update(headers)
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Making {method} request to: {url} (attempt {attempt + 1}/{self.max_retries})")
                
                response = self.session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=data,
                    headers=request_headers,
                    verify=self.verify_ssl
                )
                
                # Handle authentication errors
                if response.status_code == 401:
                    logger.warning("Token expired, re-authenticating...")
                    self.authenticate()
                    request_headers['Authorization'] = f'Bearer {self.bearer_token}'
                    continue
                
                response.raise_for_status()
                
                # Parse JSON response
                try:
                    response_data = response.json()
                    logger.info(f"Request successful after {attempt + 1} attempts")
                    return response_data
                except json.JSONDecodeError:
                    logger.warning("Response is not valid JSON, returning raw text")
                    return {"raw_response": response.text}
                    
            except requests.RequestException as e:
                logger.warning(f"Request attempt {attempt + 1} failed: {e}")
                if attempt == self.max_retries - 1:
                    error_msg = f"Request failed after {self.max_retries} attempts: {e}"
                    logger.error(error_msg)
                    raise PMGAPIError(error_msg)
    
    def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None,
            headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Make GET request"""
        return self.make_request('GET', endpoint, params=params, headers=headers)
    
    def post(self, endpoint: str, data: Optional[Dict[str, Any]] = None,
             params: Optional[Dict[str, Any]] = None,
             headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Make POST request"""
        return self.make_request('POST', endpoint, params=params, data=data, headers=headers)
    
    def close(self) -> None:
        """Close the session"""
        if self.session:
            self.session.close()
            logger.info("PMG API Client session closed")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()