"""
PMG Issue AI Pipeline - Issue Classification Module
"""

import json
import requests
import logging
from typing import Dict, Any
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


class ClassificationModel:
    """
    Model for classifying infrastructure project issues into predefined categories
    Preserves all original logic from classification_model.py
    """
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize the classification model with LLM API configuration"""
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
        
        logger.info("ClassificationModel initialized")
    
    def _call_llm_api(self, prompt: str) -> str:
        """
        Call LLM API for issue classification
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
    
    def _prepare_issue_text(self, issue_data: Dict[str, Any]) -> str:
        """
        Prepare issue text from the uploaded JSON data
        Same logic as original main.py
        """
        issue_text = json.dumps({
            "Issue_Description": issue_data.get("issueDescription", ""),
            "Latest Issue Comment (Ministry/State)": issue_data.get("latestIssueCommentMinistryOrState", ""),
            "Latest Meeting Minutes": issue_data.get("latestMeetingDecision", ""),
            "Historical_Comments": [c.get("comment", "") for c in issue_data.get("comments", [])],
            "Historical_Actions": [d.get("meetingDecision", "") for d in issue_data.get("decisions", [])]
        })
        
        return issue_text
    
    def classify_issue(self, issue_data: Dict[str, Any]) -> str:
        """
        Classify the project issue into one of the predefined categories
        Uses the exact same logic and prompt as original main.py
        
        Args:
            issue_data: Dictionary containing issue information from uploaded JSON
            
        Returns:
            str: The issue classification category
        """
        logger.info("Classifying project issue")
        
        try:
            # Prepare issue text
            issue_text = self._prepare_issue_text(issue_data)
            
            # Classification prompt (exact same as original main.py)
            prompt_classification = f"""You are an expert project issue classifier for infrastructure and development projects. Based on the input data, classify the issue into ONE of the following 8 categories:

**CLASSIFICATION CATEGORIES:**

1. **LAND & ACQUISITION ISSUES**
   - Scope: Land acquisition delays, encroachment removal, possession handover, compensation disputes
   - Sub-types: Land Acquisition, Land Encroachment, Demand High Compensation
   - Keywords: land acquisition, compensation, possession, encroachment, demarcation, revenue records
   - Example: "Demarcation of land and removal of encroachment pending on the land along railway line"

2. **REGULATORY APPROVALS & PERMISSIONS**
   - Scope: Pending government approvals, NOCs, environmental clearances, statutory permissions
   - Sub-types: Approval pending, Lease pending, RoW (Right of Way) Permission
   - Keywords: approval, NOC, clearance, permission, license, statutory, regulatory
   - Example: "Pending permission/NOC by DUSIB for relocation of shops/structures"

3. **UTILITY & INFRASTRUCTURE COORDINATION**
   - Scope: Electricity connections, utility shifting, water resources, coordination with utility providers
   - Sub-types: Electricity issue, Water resources issue, Waiver of Maintenance charges
   - Keywords: utility shifting, electrical, power lines, water, telecom, infrastructure coordination
   - Example: "Shifting of electrical poles and lines going through AIIMS Rewari campus"

4. **ROADS & CONNECTIVITY**
   - Scope: Access roads, connectivity infrastructure, transportation links
   - Sub-types: Roads Construction & Connectivity
   - Keywords: access road, connectivity, transportation, highway, bridge, road construction
   - Example: "Requirement of an access road for movement of heavy vehicle and equipment"

5. **CONSTRUCTION & EXECUTION DELAYS**
   - Scope: Construction delays, contractor issues, execution bottlenecks
   - Sub-types: Construction delay
   - Keywords: construction delay, contractor, execution, timeline, project delay, building
   - Example: Issues related to project timeline delays and execution challenges

6. **FINANCIAL & DISBURSEMENT**
   - Scope: Payment delays, fund disbursement issues, financial approvals
   - Sub-types: Disbursement Issue
   - Keywords: payment, disbursement, funds, financial, budget, cost, money transfer
   - Example: Financial processing and payment-related bottlenecks

7. **ENVIRONMENTAL & COMPLIANCE**
   - Scope: Environmental clearances, forest permissions, compliance issues
   - Sub-types: Environmental approvals, wildlife clearances
   - Keywords: environmental clearance, forest, wildlife, ecology, compliance, green clearance
   - Example: Environmental and regulatory compliance matters

8. **STAKEHOLDER COORDINATION**
   - Scope: Multi-agency coordination, inter-ministerial issues, stakeholder alignment
   - Sub-types: Cross-departmental coordination issues
   - Keywords: coordination, inter-ministerial, multi-agency, stakeholder, departmental alignment
   - Example: Issues requiring coordination between multiple government bodies

**INSTRUCTIONS:**
- Analyze the issue description, comments, meeting minutes, and actions carefully
- Identify the primary bottleneck or challenge that is causing the delay
- Select the MOST APPROPRIATE single category based on the core issue
- Consider the main stakeholders involved and the type of resolution required
- Provide ONLY the exact category name as output (e.g., "UTILITY & INFRASTRUCTURE COORDINATION")

**INPUT DATA:** {issue_text}

**CLASSIFICATION:**"""
            
            # Get classification from LLM
            classification = self._call_llm_api(prompt_classification)
            
            logger.info(f"Issue classified as: {classification}")
            
            return classification
            
        except Exception as e:
            logger.error(f"Error classifying issue: {e}")
            raise