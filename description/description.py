"""
PMG Issue AI Pipeline - Description Generation Module
Generates short and detailed descriptions for infrastructure issues
"""

import json
import requests
import logging
from typing import Dict, Any, Tuple
import urllib3
from pathlib import Path
import sys

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_settings

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)


class DescriptionModel:
    """
    Model for generating short and detailed descriptions of infrastructure issues
    Preserves all original logic from description_model.py
    """
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize the description model with LLM API configuration"""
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
        
        logger.info("DescriptionModel initialized")
    
    def _call_llm_api(self, prompt: str) -> str:
        """
        Call LLM API for generating descriptions
        Same logic as original main.py with better error handling
        """
        headers = {
            "Authorization": f"Bearer {self.llm_token}",
            "Cookie": "SERVERID=api-manager",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            # "max_tokens": 2000
        }
        
        try:
            response = requests.post(self.llm_url, headers=headers, json=payload, verify=False)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
        except requests.Timeout:
            raise Exception("AI service is not responding (timeout). Please try again later.")
        except requests.ConnectionError:
            raise Exception("Unable to connect to AI service. Please check your internet connection.")
        except requests.HTTPError as e:
            if e.response.status_code == 401:
                raise Exception("AI service authentication failed. Please contact administrator.")
            elif e.response.status_code == 429:
                raise Exception("AI service is busy. Please try again in a few minutes.")
            elif e.response.status_code >= 500:
                raise Exception("AI service is temporarily unavailable. Please try again later.")
            else:
                raise Exception("AI service error. Please try again later.")
        except (KeyError, IndexError, json.JSONDecodeError):
            raise Exception("Invalid response from AI service. Please try again.")
        except Exception as e:
            raise Exception("AI service is not working. Please try again later.")
    
    def _prepare_issue_text(self, issue_data: Dict[str, Any]) -> Tuple[str, bool, str]:
        """
        Prepare issue text from the uploaded JSON data
        Same logic as original main.py
        """
        issue_resolved_date = issue_data.get("issueResolvedDate")
        if issue_resolved_date and issue_resolved_date not in ["null", "None", "none", "None", "none", "Null", ""]:
            issue_resolve = True
        else:
            issue_resolve = False
        
        issue_text = json.dumps({
            "Issue_Description": issue_data.get("issueDescription", ""),
            "Latest Issue Comment (Ministry/State)": issue_data.get("latestIssueCommentMinistryOrState", ""),
            "Latest Meeting Minutes": issue_data.get("latestMeetingDecision", ""),
            "Historical_Comments": [c.get("comment", "") for c in issue_data.get("comments", [])],
            "Historical_Actions": [d.get("meetingDecision", "") for d in issue_data.get("decisions", [])]
        })
        
        return issue_text, issue_resolve, issue_resolved_date
    
    def generate_short_summary(self, issue_text: str, issue_resolve: bool, issue_resolved_date: str) -> str:
        """
        Generate short summary using original prompt style
        Exact same logic as original main.py
        """
        if issue_resolve:
            prompt_template_short = f"""You are an expert summary generator. 
        
        Here are some CRITICAL INSTRUCTIONS that you must follow:
        - Do NOT start with phrases like "Here is the summary", "The issue involves", "This summary shows", or any introductory text
        - Do NOT use bullet points or numbering
        - Write in complete sentences that flow naturally
        - Start directly with the core issue or problem statement

        Your task is to read the input text and produce a clear, concise, and accurate short summary in just two or three lines based on the input text. 
        Focus on the main issue, what was discussed in the last meeting and what action has to be taken. Avoid redundancy, remove filler content, and ensure the output is easy to understand.
        Make sure to mention key stakeholders, deadlines, and current status if available. Along with the info about the issue, please menton one crisp line in the end that the issue is resolved (in 5-6 words in the end). This issue is resolved on {issue_resolved_date}.

        Input text: {issue_text}

        Provide short summary:"""

        else:
            prompt_template_short = f"""You are an expert summary generator. 
            Here are some CRITICAL INSTRUCTIONS that you must follow:
            - Do NOT start with phrases like "Here is the summary", "The issue involves", "This summary shows", or any introductory text
            - Do NOT use bullet points or numbering
            - Write in complete sentences that flow naturally
            - Start directly with the core issue or problem statement

            Your task is to read the input text and produce a clear, concise, and accurate short summary in just two or three lines based on the input text. 
            Focus on the main issue, what was discussed in the last meeting and what action has to be taken. Avoid redundancy, remove filler content, and ensure the output is easy to understand.
            Make sure to mention key stakeholders, deadlines, and current status if available.

            Input text: {issue_text}

            Provide short summary:"""
            
        return self._call_llm_api(prompt_template_short)
    
    def generate_detailed_summary(self, issue_text: str) -> str:
        """
        Generate detailed summary using original prompt style
        Exact same logic as original main.py
        """
        prompt_template_detailed = f"""You are an expert project issue summarizer. Read the input text containing issue details such as issue title, description, last meeting minutes, updates, comments, and actions, and 
produce a single clear, consolidated paragraph that captures all key and relevant information. The summary must be detailed descriptive, professional, and precise, with no redundancy, filler, or vague phrasing. 
Do not create separate sections or headings; instead, merge all the issue details in the consolidated way into one seamless narrative and process flow such as:
issue description, any updates or comments on that, anything decided in the last meeting and what are the actions taken etc.
The output should be self-contained so the reader does not need to refer to the original text, and it should only include all the important, useful context without repeating information.
Include the complete chain of events chronologically: what is the issue → what actions were taken → current status → meeting decisions → next steps → timeline.
Mention all key stakeholders, amounts, dates, and dependencies clearly.

Input text: {issue_text}

Provide detailed summary:"""
        
        return self._call_llm_api(prompt_template_detailed)
    
    def generate_descriptions(self, issue_data: Dict[str, Any]) -> Tuple[str, str]:
        """
        Generate both short and detailed descriptions for an issue
        
        Args:
            issue_data: Dictionary containing issue information from uploaded JSON
            
        Returns:
            Tuple[str, str]: (short_summary, detailed_summary)
        """
        logger.info("Generating descriptions for issue")
        
        try:
            # Prepare issue text
            issue_text, issue_resolve, issue_resolved_date = self._prepare_issue_text(issue_data)
            
            # Generate short summary
            short_summary = self.generate_short_summary(issue_text, issue_resolve, issue_resolved_date)
            
            # Generate detailed summary
            detailed_summary = self.generate_detailed_summary(issue_text)
            
            logger.info("Descriptions generated successfully")
            
            return short_summary, detailed_summary
            
        except Exception as e:
            logger.error(f"Error generating descriptions: {e}")
            raise