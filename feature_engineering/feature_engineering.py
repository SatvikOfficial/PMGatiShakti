import json
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging
from collections import Counter
import requests
import warnings
import os
from pathlib import Path
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GatiShaktiFeatureEngineer:
    """
    Enhanced feature engineering pipeline
    """
    
    def __init__(self, config: Dict[str, Any], use_llm: bool = True):
        self.config = config
        self.use_llm = use_llm
        
        # Get paths from config
        self.data_paths = config.get('data_paths', {})
        self.features_data_dir = self.data_paths.get('features_data_dir', 'data/features/')
        self.all_issues_features_file = self.data_paths.get('all_issues_features_file', 'data/features/all_issues_features.json')
        self.resolved_issues_features_file = self.data_paths.get('resolved_issues_features_file', 'data/features/resolved_issues_features.json')
        self.open_issues_features_file = self.data_paths.get('open_issues_features_file', 'data/features/open_issues_features.json')
        self.merged_issues_file = self.data_paths.get('merged_issues_file', 'data/processed/merged_issues.json')
        
        # Create features directory if it doesn't exist
        os.makedirs(self.features_data_dir, exist_ok=True)
        
        # LLM API configuration
        self.llm_url = "https://apis.airawat.cdac.in/negd/v1/chat/completions"
        self.llm_token = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJ5YUtYUGtLZ1lKSUNqRTg3dHUwVnBUS3R5UUhxaUk1cyJ9.wJbzY_YRXGBug9sO1EYSwiCkRrI1bKnOL3uxSITxV94"
            
        # Define keywords for traditional features
        self.weather_keywords = [
            'rain', 'rainfall', 'monsoon', 'flood', 'cyclone', 'weather', 
            'storm', 'drought', 'heavy rain', 'precipitation', 'seasonal',
            'wet season', 'dry season', 'waterlogging', 'inundation'
        ]
        
        self.delay_risk_keywords = [
            'delay', 'postpone', 'extend', 'behind schedule', 'overrun',
            'revised date', 'rescheduled', 'pending', 'awaiting', 'stuck',
            'bottleneck', 'hindrance', 'obstacle', 'resistance', 'protest'
        ]
        
        self.urgency_keywords = [
            'urgent', 'immediate', 'critical', 'emergency', 'expedite',
            'priority', 'asap', 'deadline', 'time-sensitive', 'crucial'
        ]
        
        self.stakeholder_types = [
            'ministry', 'department', 'government', 'secretary', 'collector',
            'commissioner', 'dfo', 'forest', 'railway', 'nhai', 'state govt',
            'central govt', 'district', 'pmu', 'piu', 'user agency'
        ]

    def extract_traditional_features(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Extract traditional/rule-based features"""
        features = {}
        
        # 1. DIRECT CATEGORICAL FEATURES
        features.update({
            'feat_issue_category': record.get('issueCategory', ''),
            'feat_issue_sub_category': record.get('issueSubCategory', ''),
            'feat_project_stage': record.get('projectStage', ''),
            'feat_project_phase': record.get('projectPhase', ''),
            'feat_responsible_authority': record.get('responsibleAuthority', ''),
            'feat_issue_status': record.get('issueStatus', ''),
            'feat_sector': record.get('sector', ''),
            'feat_sub_sector': record.get('subSector', ''),
            'feat_districts': record.get('districts', ''),
            'feat_project_classification': record.get('projectClassification', ''),
            'feat_sponsoring_ministry': record.get('sponsoringMinistryState', ''),
            'feat_sponsoring_department': record.get('sponsoringDepartment', ''),
            'feat_implementation_stage': record.get('implementationStage', ''),
            'feat_implementation_mode': record.get('implementationMode', ''),
            'feat_escalation_level': record.get('issueEscalationLevel', ''),
            'feat_recipient_group': record.get('recipientGroup', ''),
            'feat_project_zone': record.get('projectZone', []),
            'feat_locations': record.get('locations', [])
        })
        
        # 2. NUMERICAL/FINANCIAL FEATURES
        features.update({
            'feat_project_cost': self._safe_float(record.get('projectCost')),
            'feat_original_project_cost': self._safe_float(record.get('originalProjectCost')),
            'feat_revised_project_cost': self._safe_float(record.get('revisedProjectCost')),
            'feat_physical_progress': self._safe_float(record.get('actualPhysicalProgress')),
            'feat_financial_progress': self._safe_float(record.get('actualFinancialProgress')),
            'feat_cost_overrun_percent': self._safe_float(record.get('costOverrunP')),
            'feat_time_overrun_percent': self._safe_float(record.get('timeOverrunP')),
            'feat_time_overrun_days': self._safe_float(record.get('timeOverrunDays')),
            'feat_project_delay_years': self._safe_float(record.get('projectDelayInYears')),
            'feat_number_of_issues': self._safe_int(record.get('numberOfIssues')),
            'feat_issues_open': self._safe_int(record.get('issuesOpen')),
            'feat_issues_closed': self._safe_int(record.get('issuesClosed')),
            'feat_issues_resolved': self._safe_int(record.get('issuesResolved')),
            'feat_comments_count': self._safe_int(record.get('comments_count')),
            'feat_decisions_count': self._safe_int(record.get('decisions_count'))
        })
        
        # 3. DATE-BASED FEATURES
        features.update(self._extract_date_features(record))
        
        # 4. ADVANCED TIME-BASED FEATURES
        features.update(self._extract_advanced_time_features(record))
        
        # 4.1. TIME FEATURE SUMMARY
        # features.update(self._create_time_feature_summary(record))
        
        # 5. TEXT-BASED PATTERN FEATURES
        combined_text = record.get('combined_text', '')
        features.update(self._extract_text_pattern_features(combined_text))
        
        # 6. COMMENTS AND DECISIONS ANALYSIS
        features.update(self._analyze_comments_decisions(record))
        
        # 7. GEOGRAPHIC FEATURES
        features.update(self._extract_geographic_features(record))
        
        # 8. PROJECT PERFORMANCE TIERS
        features.update(self._create_performance_tiers(record))
        
        return features
    
    def _extract_date_features(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Extract date-based features"""
        features = {}
        
        # Parse key dates
        issue_creation = self._parse_date(record.get('issueCreationDate'))
        issue_resolved = self._parse_date(record.get('issueResolvedDate'))
        project_start = self._parse_date(record.get('implementationStartDate'))
        target_completion = self._parse_date(record.get('anticipatedTargetDateOfCompletion'))
        
        if issue_creation:
            features.update({
                'feat_issue_creation_year': issue_creation.year,
                'feat_issue_creation_month': issue_creation.month,
                'feat_issue_creation_quarter': (issue_creation.month - 1) // 3 + 1,
                'feat_issue_age_days': (datetime.now() - issue_creation).days
            })
            
            # Monsoon season indicator (June-September in India)
            features['feat_created_during_monsoon'] = 1 if issue_creation.month in [6, 7, 8, 9] else 0
        
        if issue_creation and issue_resolved:
            resolution_time = (issue_resolved - issue_creation).days
            features['feat_resolution_time_days'] = resolution_time
            features['resolution_time_days'] = resolution_time
            features['feat_resolution_time_category'] = self._categorize_resolution_time(resolution_time)
        else:
            features['resolution_time_days'] = None
        
        return features
    
    def _extract_advanced_time_features(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Extract advanced time-based features for delay analysis"""
        features = {}
        
        # Parse all relevant dates
        issue_creation = self._parse_date(record.get('issueCreationDate'))
        issue_resolved = self._parse_date(record.get('issueResolvedDate'))
        original_tentative = self._parse_date(record.get('originalTentativeIssueResolutionDate'))
        latest_tentative = self._parse_date(record.get('latestTentativeIssueResolutionDate'))
        issue_on_hold = self._parse_date(record.get('issueOnHoldDate'))
        pending_pmg = self._parse_date(record.get('issuePendingWithPMGDate'))
        pending_rm_rs = self._parse_date(record.get('issuePendingWithRmOrRsDate'))
        
        today = datetime.now()
        issue_status = record.get('issueStatus', '')
        
        # Helper function to calculate difference in days (clamped to 0 or above)
        def safe_days_diff(end_date, start_date):
            if end_date is None or start_date is None:
                return None
            diff_days = (end_date - start_date).days
            return max(0, diff_days) if diff_days is not None else None
        
        # 1. Delay Time: Difference between resolved date and original tentative date
        if issue_resolved and original_tentative:
            features['feat_delay_time'] = safe_days_diff(issue_resolved, original_tentative)
        else:
            features['feat_delay_time'] = None
        
        # 2. Resolution time: Difference between resolved date and creation date
        if issue_resolved and issue_creation:
            features['feat_diff_resolved_start'] = safe_days_diff(issue_resolved, issue_creation)
        else:
            features['feat_diff_resolved_start'] = None
        
        # 3. Tentative timeline: Difference between original tentative and creation date
        if original_tentative and issue_creation:
            features['feat_diff_tentative_start'] = safe_days_diff(original_tentative, issue_creation)
        else:
            features['feat_diff_tentative_start'] = None
        
        # 4. Hold time: Difference between hold date and creation date
        if issue_on_hold and issue_creation:
            features['feat_diff_hold_start'] = safe_days_diff(issue_on_hold, issue_creation)
        else:
            features['feat_diff_hold_start'] = None
        
        # 5. Time since hold: Difference between today and hold date (only for open issues)
        if issue_on_hold and issue_status != 'Resolved':
            features['feat_diff_today_hold'] = safe_days_diff(today, issue_on_hold)
        else:
            features['feat_diff_today_hold'] = None
        
        # 6. Time since pending with PMG: Difference between today and PMG pending date (only for open issues)
        if pending_pmg and issue_status != 'Resolved':
            features['feat_diff_today_pending_pmg'] = safe_days_diff(today, pending_pmg)
        else:
            features['feat_diff_today_pending_pmg'] = None
        
        # 7. Time since pending with RM/RS: Difference between today and RM/RS pending date (only for open issues)
        if pending_rm_rs and issue_status != 'Resolved':
            features['feat_diff_today_pending_rm_rs'] = safe_days_diff(today, pending_rm_rs)
        else:
            features['feat_diff_today_pending_rm_rs'] = None
        
        # 8. Time since latest tentative: Difference between today and latest tentative date (only for open issues)
        if latest_tentative and issue_status != 'Resolved':
            features['feat_diff_today_tentative'] = safe_days_diff(today, latest_tentative)
        else:
            features['feat_diff_today_tentative'] = None
        
        return features
    
    def _create_time_feature_summary(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Create summary features from the advanced time features"""
        features = {}
        
        # Get the advanced time features
        time_features = self._extract_advanced_time_features(record)
        
        # Count non-null time features
        non_null_count = sum(1 for v in time_features.values() if v is not None)
        features['feat_time_data_completeness'] = non_null_count / len(time_features) if time_features else 0
        
        # Check if issue has delay (delay_time > 0)
        delay_time = time_features.get('feat_delay_time')
        features['feat_has_delay'] = 1 if delay_time and delay_time > 0 else 0
        
        # Check if issue is overdue (today vs tentative dates)
        today_tentative = time_features.get('feat_diff_today_tentative')
        features['feat_is_overdue'] = 1 if today_tentative and today_tentative > 0 else 0
        
        # Calculate delay severity
        if delay_time is not None:
            if delay_time <= 30:
                features['feat_delay_severity'] = 'Low'
            elif delay_time <= 90:
                features['feat_delay_severity'] = 'Medium'
            elif delay_time <= 365:
                features['feat_delay_severity'] = 'High'
            else:
                features['feat_delay_severity'] = 'Critical'
        else:
            features['feat_delay_severity'] = 'Unknown'
        
        return features
    
    def _extract_text_pattern_features(self, text: str) -> Dict[str, Any]:
        """Extract pattern-based features from text"""
        if not text:
            return {}
            
        text_lower = text.lower()
        features = {}
        
        # Weather-related features
        weather_mentions = sum(1 for keyword in self.weather_keywords if keyword in text_lower)
        features['feat_weather_mentions'] = weather_mentions
        features['feat_has_weather_impact'] = 1 if weather_mentions > 0 else 0
        
        # Delay risk indicators
        delay_mentions = sum(1 for keyword in self.delay_risk_keywords if keyword in text_lower)
        features['feat_delay_risk_score'] = min(delay_mentions, 10)
        features['feat_high_delay_risk'] = 1 if delay_mentions >= 3 else 0
        
        # Urgency indicators
        urgency_mentions = sum(1 for keyword in self.urgency_keywords if keyword in text_lower)
        features['feat_urgency_score'] = min(urgency_mentions, 5)
        features['feat_high_urgency'] = 1 if urgency_mentions >= 2 else 0
        
        # Stakeholder complexity
        stakeholder_mentions = sum(1 for stakeholder in self.stakeholder_types if stakeholder in text_lower)
        features['feat_stakeholder_complexity'] = stakeholder_mentions
        features['feat_multi_stakeholder'] = 1 if stakeholder_mentions >= 3 else 0
        
        # Land acquisition indicators
        land_keywords = ['land acquisition', 'land', 'compensation', 'resettlement', 'rehabilitation']
        land_mentions = sum(1 for keyword in land_keywords if keyword in text_lower)
        features['feat_land_related'] = 1 if land_mentions > 0 else 0
        
        # Forest clearance indicators
        forest_keywords = ['forest', 'clearance', 'wildlife', 'environmental', 'moef', 'stage-i', 'stage-ii']
        forest_mentions = sum(1 for keyword in forest_keywords if keyword in text_lower)
        features['feat_forest_related'] = 1 if forest_mentions > 0 else 0
        
        # Legal/Regulatory complexity
        legal_keywords = ['court', 'legal', 'noc', 'approval', 'clearance', 'license', 'permit']
        legal_mentions = sum(1 for keyword in legal_keywords if keyword in text_lower)
        features['feat_regulatory_complexity'] = legal_mentions
        
        return features
    
    def _analyze_comments_decisions(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze comments and decisions for patterns"""
        features = {}
        
        comments = record.get('comments', [])
        decisions = record.get('decisions', [])
        
        # Comments analysis
        if comments:
            comment_lengths = [len(c.get('comment', '')) for c in comments]
            features['feat_avg_comment_length'] = np.mean(comment_lengths)
            features['feat_max_comment_length'] = max(comment_lengths)
            features['feat_has_attachments'] = 1 if any(c.get('attachmentLink') for c in comments) else 0
        
        # Decisions analysis
        if decisions:
            meeting_types = [d.get('meetingType', '') for d in decisions]
            features['feat_unique_meeting_types'] = len(set(meeting_types))
            features['feat_cabinet_meetings'] = sum(1 for mt in meeting_types if 'cabinet' in mt.lower())
            features['feat_dpiit_meetings'] = sum(1 for mt in meeting_types if 'dpiit' in mt.lower())
            
            # Task completion analysis
            task_dates = [d.get('taskCompletionDate') for d in decisions if d.get('taskCompletionDate')]
            features['feat_has_task_deadlines'] = len(task_dates)
            features['feat_escalation_pattern'] = self._analyze_escalation_pattern(decisions)
        
        return features
    
    def _extract_geographic_features(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Extract geographic and regional features"""
        features = {}
        
        locations = record.get('locations', [])
        districts = record.get('districts', '')
        
        if locations:
            features['feat_multi_state'] = 1 if len(locations) > 1 else 0
            features['feat_state_count'] = len(locations)
            features['feat_primary_state'] = locations[0] if locations else ''
            
            # Regional categorization
            north_states = ['punjab', 'haryana', 'himachal pradesh', 'uttarakhand', 'delhi']
            south_states = ['kerala', 'karnataka', 'tamil nadu', 'andhra pradesh', 'telangana']
            east_states = ['west bengal', 'odisha', 'jharkhand', 'bihar']
            west_states = ['maharashtra', 'gujarat', 'rajasthan', 'goa']
            
            primary_state_lower = locations[0].lower() if locations else ''
            if any(state in primary_state_lower for state in north_states):
                features['feat_region'] = 'North'
            elif any(state in primary_state_lower for state in south_states):
                features['feat_region'] = 'South'
            elif any(state in primary_state_lower for state in east_states):
                features['feat_region'] = 'East'
            elif any(state in primary_state_lower for state in west_states):
                features['feat_region'] = 'West'
            else:
                features['feat_region'] = 'Other'
        
        # Tribal/sensitive area indicators
        sensitive_keywords = ['tribal', 'forest', 'wildlife', 'protected', 'reserve']
        combined_location_text = f"{districts} {' '.join(locations)}".lower()
        features['feat_sensitive_area'] = 1 if any(kw in combined_location_text for kw in sensitive_keywords) else 0
        
        return features
    
    def _create_performance_tiers(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Create performance-based tier features"""
        features = {}
        
        # Cost overrun tiers
        cost_overrun = self._safe_float(record.get('costOverrunP', 0))
        if cost_overrun == 0:
            features['feat_cost_performance'] = 'On Budget'
        elif cost_overrun <= 10:
            features['feat_cost_performance'] = 'Minor Overrun'
        elif cost_overrun <= 25:
            features['feat_cost_performance'] = 'Moderate Overrun'
        else:
            features['feat_cost_performance'] = 'Major Overrun'
        
        # Time overrun tiers
        time_overrun = self._safe_float(record.get('timeOverrunP', 0))
        if time_overrun == 0:
            features['feat_time_performance'] = 'On Time'
        elif time_overrun <= 20:
            features['feat_time_performance'] = 'Minor Delay'
        elif time_overrun <= 50:
            features['feat_time_performance'] = 'Moderate Delay'
        else:
            features['feat_time_performance'] = 'Major Delay'
        
        # Project complexity score
        complexity_factors = [
            record.get('comments_count', 0) > 5,
            record.get('decisions_count', 0) > 3,
            self._safe_float(record.get('projectCost', 0)) > 1000,
            record.get('implementationMode') == 'PPP',
            len(record.get('locations', [])) > 1
        ]
        features['feat_complexity_score'] = sum(complexity_factors)
        
        return features

    
    def extract_genai_features(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Extract 14 manual features + additional clustering features using LLM"""
        if not self.use_llm:
            logger.warning("LLM usage is disabled. Skipping GenAI features.")
            return {}
        
        # Prepare comprehensive text from all relevant fields
        combined_text = self._prepare_text_for_analysis(record)
        
        features = {}
        
        # Extract the 14 manual features
        features.update(self._extract_14_manual_features(combined_text))
        
        # Extract additional clustering features
        features.update(self._extract_clustering_features(record, combined_text))
        
        return features
    
    def _prepare_text_for_analysis(self, record: Dict[str, Any]) -> str:
        """Prepare comprehensive text from all relevant fields"""
        text_fields = [
            record.get('issueTitle', ''),
            record.get('issueDescription', ''),
            record.get('projectTitle', ''),
            record.get('projectDescription', ''),
            record.get('combined_text', '')
        ]
        
        combined_text = ' '.join(filter(None, text_fields))
        return combined_text[:40000]  # Limit to avoid token limits
    
    # =====================
    # 14 MANUAL FEATURES
    # =====================
    
    def _extract_14_manual_features(self, combined_text: str) -> Dict[str, Any]:
        """Extract the 14 manual features using individual LLM calls"""
        features = {}
        
        # 1. Primary Issue Type
        features['feat_manual_issue_type'] = self._get_primary_issue_type(combined_text)
        
        # 2. Stakeholder Complexity Score  
        features['feat_manual_stakeholder_complexity'] = self._get_stakeholder_complexity_score(combined_text)
        
        # 3. Resolution Strategy Type
        features['feat_manual_resolution_strategy'] = self._get_resolution_strategy_type(combined_text)
        
        # 4. Timeline Criticality
        features['feat_manual_timeline_criticality'] = self._get_timeline_criticality(combined_text)
        
        # 5. Geographic Impact Scope
        features['feat_manual_geographic_scope'] = self._get_geographic_impact_scope(combined_text)
        
        # 6. Bureaucratic Complexity Level
        features['feat_manual_bureaucratic_complexity'] = self._get_bureaucratic_complexity_level(combined_text)
        
        # 7. Environmental Impact Category
        features['feat_manual_environmental_impact'] = self._get_environmental_impact_category(combined_text)
        
        # 8. Financial Complexity Level
        features['feat_manual_financial_complexity'] = self._get_financial_complexity_level(combined_text)
        
        # 9. Seasonal Work Dependency
        features['feat_manual_seasonal_dependency'] = self._get_seasonal_work_dependency(combined_text)
        
        # 10. Public Interest Sensitivity
        features['feat_manual_public_sensitivity'] = self._get_public_interest_sensitivity(combined_text)
        
        # 11. Legal Risk Assessment
        features['feat_manual_legal_risk'] = self._get_legal_risk_assessment(combined_text)
        
        # 12. Technology Dependency
        features['feat_manual_tech_dependency'] = self._get_technology_dependency(combined_text)
        
        # 13. Infrastructure Type Specificity
        features['feat_manual_infrastructure_type'] = self._get_infrastructure_type_specificity(combined_text)
        
        # 14. Community Displacement Scale
        features['feat_manual_displacement_scale'] = self._get_community_displacement_scale(combined_text)
        
        return features
    
    def _get_primary_issue_type(self, text: str) -> str:
        """Get Primary Issue Type"""
        prompt = f"""Classify this project issue into ONE category:

LAND_ACQUISITION - Land acquisition delays, compensation disputes, encroachment
REGULATORY_APPROVALS - Pending NOCs, clearances, statutory permissions  
UTILITY_INFRASTRUCTURE - Electricity, water, telecom shifting/coordination
ROADS_CONNECTIVITY - Access roads, transportation links, connectivity
CONSTRUCTION_EXECUTION - Construction delays, contractor issues, execution bottlenecks
FINANCIAL_DISBURSEMENT - Payment delays, fund disbursement, financial approvals
ENVIRONMENTAL_COMPLIANCE - Environmental clearances, forest permissions, compliance
STAKEHOLDER_COORDINATION - Multi-agency coordination, inter-ministerial alignment

Text: {text}

Respond with only the category name."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_options = ['LAND_ACQUISITION', 'REGULATORY_APPROVALS', 'UTILITY_INFRASTRUCTURE', 
                           'ROADS_CONNECTIVITY', 'CONSTRUCTION_EXECUTION', 'FINANCIAL_DISBURSEMENT', 
                           'ENVIRONMENTAL_COMPLIANCE', 'STAKEHOLDER_COORDINATION']
            
            if response in valid_options:
                return response
            else:
                # Fallback logic
                text_lower = text.lower()
                if any(word in text_lower for word in ['land', 'acquisition', 'compensation']):
                    return 'LAND_ACQUISITION'
                elif any(word in text_lower for word in ['noc', 'clearance', 'approval']):
                    return 'REGULATORY_APPROVALS'
                elif any(word in text_lower for word in ['forest', 'environmental', 'wildlife']):
                    return 'ENVIRONMENTAL_COMPLIANCE'
                else:
                    return 'STAKEHOLDER_COORDINATION'
        except:
            return 'REGULATORY_APPROVALS'
    
    def _get_stakeholder_complexity_score(self, text: str) -> int:
        """Get Stakeholder Complexity Score (1-4)"""
        prompt = f"""Rate stakeholder complexity from 1-4:

1 - Single department/agency
2 - Two departments coordination  
3 - Cross-ministry coordination (2-3 ministries)
4 - Central + state + local + private stakeholders

Text: {text}

Respond with only the number (1, 2, 3, or 4)."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            score = int(response) if response.isdigit() and 1 <= int(response) <= 4 else 2
            return score
        except:
            # Fallback
            text_lower = text.lower()
            stakeholder_count = len([s for s in self.stakeholder_types if s in text_lower])
            return min(max(stakeholder_count, 1), 4)
    
    def _get_resolution_strategy_type(self, text: str) -> str:
        """Get Resolution Strategy Type"""
        prompt = f"""Choose the best resolution strategy:

Administrative - Routine document processing, standard approvals
Negotiation - Stakeholder discussions, compromise needed
Technical_Solution - Engineering fixes, design modifications
Legal_Intervention - Court cases, legal process required
Policy_Escalation - High-level intervention, policy change
Financial_Resolution - Budget allocation, payment processing
Community_Engagement - Public consultation, social acceptance

Text: {text}

Respond with only the strategy name."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_strategies = ['Administrative', 'Negotiation', 'Technical_Solution', 'Legal_Intervention',
                              'Policy_Escalation', 'Financial_Resolution', 'Community_Engagement']
            
            if response in valid_strategies:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                if any(word in text_lower for word in ['court', 'legal', 'litigation']):
                    return 'Legal_Intervention'
                elif any(word in text_lower for word in ['budget', 'payment', 'fund']):
                    return 'Financial_Resolution'
                else:
                    return 'Administrative'
        except:
            return 'Administrative'
    
    def _get_timeline_criticality(self, text: str) -> str:
        """Get Timeline Criticality"""
        prompt = f"""Assess timeline criticality:

Low - No specific deadline pressure
Medium - Target dates but flexible
High - Fixed deadlines, milestone dependent  
Critical - Project completion blocked, urgent intervention needed

Text: {text}

Respond with only the level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['Low', 'Medium', 'High', 'Critical']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                urgency_score = sum(1 for word in self.urgency_keywords if word in text_lower)
                if urgency_score >= 3:
                    return 'Critical'
                elif urgency_score >= 2:
                    return 'High'
                elif urgency_score >= 1:
                    return 'Medium'
                else:
                    return 'Low'
        except:
            return 'Medium'
    
    def _get_geographic_impact_scope(self, text: str) -> str:
        """Get Geographic Impact Scope"""
        prompt = f"""Determine geographic impact scope:

Local - Single district/city impact
Regional - Multiple districts within state
State - Entire state impact
Multi_State - Cross-state coordination
National - National-level significance

Text: {text}

Respond with only the scope."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_scopes = ['Local', 'Regional', 'State', 'Multi_State', 'National']
            
            if response in valid_scopes:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                if any(word in text_lower for word in ['national', 'country', 'india']):
                    return 'National'
                elif any(word in text_lower for word in ['multi-state', 'interstate']):
                    return 'Multi_State'
                elif any(word in text_lower for word in ['state', 'statewide']):
                    return 'State'
                else:
                    return 'Local'
        except:
            return 'Local'
    
    def _get_bureaucratic_complexity_level(self, text: str) -> str:
        """Get Bureaucratic Complexity Level"""
        prompt = f"""Rate bureaucratic complexity:

Low - Single approval authority
Medium - Multiple approvals within hierarchy
High - Cross-departmental approvals
Very_High - Multiple ministries + external agencies

Text: {text}

Respond with only the level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['Low', 'Medium', 'High', 'Very_High']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                approval_words = ['ministry', 'department', 'approval', 'clearance']
                approval_count = sum(1 for word in approval_words if word in text_lower)
                
                if approval_count >= 4:
                    return 'Very_High'
                elif approval_count >= 3:
                    return 'High'
                elif approval_count >= 2:
                    return 'Medium'
                else:
                    return 'Low'
        except:
            return 'Medium'
    
    def _get_environmental_impact_category(self, text: str) -> str:
        """Get Environmental Impact Category"""
        prompt = f"""Assess environmental impact:

None - No environmental considerations
Minimal - Basic environmental compliance
Moderate - Standard EIA/clearances required
Significant - Major environmental concerns
High - Protected areas, sensitive ecosystems

Text: {text}

Respond with only the category."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_categories = ['None', 'Minimal', 'Moderate', 'Significant', 'High']
            
            if response in valid_categories:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                env_keywords = ['forest', 'environmental', 'wildlife', 'protected']
                env_count = sum(1 for word in env_keywords if word in text_lower)
                
                if env_count >= 3:
                    return 'High'
                elif env_count >= 2:
                    return 'Significant'
                elif env_count >= 1:
                    return 'Moderate'
                else:
                    return 'Minimal'
        except:
            return 'Minimal'
    
    def _get_financial_complexity_level(self, text: str) -> str:
        """Get Financial Complexity Level"""
        prompt = f"""Assess financial complexity:

Low - Standard budget allocation
Medium - Multi-source funding
High - Complex financial arrangements, cost disputes
Very_High - Major cost overruns, financial restructuring

Text: {text}

Respond with only the level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['Low', 'Medium', 'High', 'Very_High']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                financial_keywords = ['budget', 'cost', 'funding', 'overrun', 'financial']
                financial_count = sum(1 for word in financial_keywords if word in text_lower)
                
                if financial_count >= 4:
                    return 'Very_High'
                elif financial_count >= 3:
                    return 'High'
                elif financial_count >= 2:
                    return 'Medium'
                else:
                    return 'Low'
        except:
            return 'Medium'
    
    def _get_seasonal_work_dependency(self, text: str) -> str:
        """Get Seasonal Work Dependency"""
        prompt = f"""Determine seasonal work dependency:

Monsoon_Dependent - Work must happen during specific months (June-Sept)
Post_Monsoon_Optimal - Best executed after monsoon (Oct-Feb)
Pre_Monsoon_Critical - Must complete before monsoon (Mar-May)
Year_Round - Can be executed any time
Winter_Preferred - Better in cooler months

Text: {text}

Respond with only the dependency type."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_dependencies = ['Monsoon_Dependent', 'Post_Monsoon_Optimal', 'Pre_Monsoon_Critical', 
                                'Year_Round', 'Winter_Preferred']
            
            if response in valid_dependencies:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                if any(word in text_lower for word in ['monsoon', 'rain', 'flood']):
                    return 'Post_Monsoon_Optimal'
                elif any(word in text_lower for word in ['winter', 'cold']):
                    return 'Winter_Preferred'
                else:
                    return 'Year_Round'
        except:
            return 'Year_Round'
    
    def _get_public_interest_sensitivity(self, text: str) -> str:
        """Get Public Interest Sensitivity"""
        prompt = f"""Rate public interest sensitivity:

Low - Technical/administrative, minimal public impact
Medium - Affects local communities, some public interest
High - Significant public impact, media attention likely
Very_High - Major public controversy, political sensitivity

Text: {text}

Respond with only the level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['Low', 'Medium', 'High', 'Very_High']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                public_keywords = ['community', 'public', 'protest', 'media', 'political']
                public_count = sum(1 for word in public_keywords if word in text_lower)
                
                if public_count >= 3:
                    return 'Very_High'
                elif public_count >= 2:
                    return 'High'
                elif public_count >= 1:
                    return 'Medium'
                else:
                    return 'Low'
        except:
            return 'Medium'
    
    def _get_legal_risk_assessment(self, text: str) -> str:
        """Get Legal Risk Assessment"""
        prompt = f"""Assess legal risk level:

Low - No legal complications
Medium - Standard legal compliance
High - Potential legal challenges
Very_High - Active litigation, court orders

Text: {text}

Respond with only the risk level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['Low', 'Medium', 'High', 'Very_High']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                legal_keywords = ['court', 'legal', 'litigation', 'law', 'judge']
                legal_count = sum(1 for word in legal_keywords if word in text_lower)
                
                if legal_count >= 3:
                    return 'Very_High'
                elif legal_count >= 2:
                    return 'High'
                elif legal_count >= 1:
                    return 'Medium'
                else:
                    return 'Low'
        except:
            return 'Low'
    
    def _get_technology_dependency(self, text: str) -> str:
        """Get Technology Dependency"""
        prompt = f"""Assess technology dependency:

No_Tech_Dependency - Manual/traditional processes
Standard_IT_Systems - Normal government IT usage
Specialized_Systems - Sector-specific technology
Advanced_Tech_Required - AI/ML, advanced analytics needed
Tech_Innovation - Cutting-edge technology implementation

Text: {text}

Respond with only the dependency level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['No_Tech_Dependency', 'Standard_IT_Systems', 'Specialized_Systems', 
                          'Advanced_Tech_Required', 'Tech_Innovation']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                tech_keywords = ['technology', 'system', 'software', 'digital', 'it']
                tech_count = sum(1 for word in tech_keywords if word in text_lower)
                
                if tech_count >= 3:
                    return 'Advanced_Tech_Required'
                elif tech_count >= 2:
                    return 'Specialized_Systems'
                elif tech_count >= 1:
                    return 'Standard_IT_Systems'
                else:
                    return 'No_Tech_Dependency'
        except:
            return 'Standard_IT_Systems'
    
    def _get_infrastructure_type_specificity(self, text: str) -> str:
        """Get Infrastructure Type Specificity"""
        prompt = f"""Classify infrastructure type:

Linear_Infrastructure - Roads, railways, pipelines, transmission lines
Point_Infrastructure - Airports, ports, power plants, hospitals
Network_Infrastructure - Telecom, internet, smart city networks
Social_Infrastructure - Schools, hospitals, community centers
Economic_Infrastructure - Markets, industrial parks, SEZs

Text: {text}

Respond with only the infrastructure type."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_types = ['Linear_Infrastructure', 'Point_Infrastructure', 'Network_Infrastructure',
                         'Social_Infrastructure', 'Economic_Infrastructure']
            
            if response in valid_types:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                if any(word in text_lower for word in ['road', 'highway', 'railway', 'pipeline']):
                    return 'Linear_Infrastructure'
                elif any(word in text_lower for word in ['airport', 'port', 'power plant']):
                    return 'Point_Infrastructure'
                elif any(word in text_lower for word in ['telecom', 'network', 'internet']):
                    return 'Network_Infrastructure'
                elif any(word in text_lower for word in ['school', 'hospital', 'health']):
                    return 'Social_Infrastructure'
                else:
                    return 'Linear_Infrastructure'
        except:
            return 'Linear_Infrastructure'
    
    def _get_community_displacement_scale(self, text: str) -> str:
        """Get Community Displacement Scale"""
        prompt = f"""Assess community displacement scale:

No_Displacement - No people affected
Minor_Displacement - <50 families
Moderate_Displacement - 50-500 families
Major_Displacement - 500-5000 families
Mass_Displacement - >5000 families

Text: {text}

Respond with only the displacement scale."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_scales = ['No_Displacement', 'Minor_Displacement', 'Moderate_Displacement',
                          'Major_Displacement', 'Mass_Displacement']
            
            if response in valid_scales:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                displacement_keywords = ['displacement', 'relocation', 'resettlement', 'families']
                displacement_count = sum(1 for word in displacement_keywords if word in text_lower)
                
                if displacement_count >= 3:
                    return 'Major_Displacement'
                elif displacement_count >= 2:
                    return 'Moderate_Displacement'
                elif displacement_count >= 1:
                    return 'Minor_Displacement'
                else:
                    return 'No_Displacement'
        except:
            return 'No_Displacement'
    

    
    def _extract_clustering_features(self, record: Dict[str, Any], combined_text: str) -> Dict[str, Any]:
        """Extract additional features for better clustering"""
        features = {}
        
        # 1. Issue Pattern Classification
        features['feat_clustering_issue_pattern'] = self._get_issue_pattern_classification(combined_text)
        
        # 2. Problem Root Cause Analysis
        features['feat_clustering_root_cause'] = self._get_problem_root_cause(combined_text)
        
        # 3. Solution Approach Categorization
        features['feat_clustering_solution_approach'] = self._get_solution_approach_category(combined_text)
        
        # 4. Issue Recurrence Pattern
        features['feat_clustering_recurrence_pattern'] = self._get_issue_recurrence_pattern(combined_text)
        
        # 5. Stakeholder Involvement Pattern
        features['feat_clustering_stakeholder_pattern'] = self._get_stakeholder_involvement_pattern(combined_text)
        
        # 6. Communication Urgency Level
        features['feat_clustering_communication_urgency'] = self._get_communication_urgency_level(combined_text)
        
        # 7. Issue Evolution Stage
        features['feat_clustering_evolution_stage'] = self._get_issue_evolution_stage(record, combined_text)
        
        return features
    
    def _get_issue_pattern_classification(self, text: str) -> str:
        """Classify the general pattern/theme of the issue"""
        prompt = f"""Classify the general pattern of this infrastructure issue:

Approval_Bottleneck - Stuck in approval processes
Resource_Constraint - Lack of resources (funds/materials/manpower)
Coordination_Gap - Poor coordination between stakeholders
Technical_Challenge - Engineering/design/technical problems
Regulatory_Hurdle - Legal/policy/compliance issues
Community_Opposition - Local resistance/social issues
Infrastructure_Dependency - Dependent on other infrastructure
Environmental_Constraint - Environmental/ecological barriers

Text: {text}

Respond with only the pattern name."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_patterns = ['Approval_Bottleneck', 'Resource_Constraint', 'Coordination_Gap', 
                            'Technical_Challenge', 'Regulatory_Hurdle', 'Community_Opposition',
                            'Infrastructure_Dependency', 'Environmental_Constraint']
            
            if response in valid_patterns:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                if any(word in text_lower for word in ['approval', 'clearance', 'permission']):
                    return 'Approval_Bottleneck'
                elif any(word in text_lower for word in ['coordination', 'multiple']):
                    return 'Coordination_Gap'
                else:
                    return 'Regulatory_Hurdle'
        except:
            return 'Regulatory_Hurdle'
    
    def _get_problem_root_cause(self, text: str) -> str:
        """Extract the fundamental root cause"""
        prompt = f"""Identify the fundamental root cause:

Process_Inefficiency - Slow/inefficient processes
Information_Gap - Lack of information/communication
Policy_Ambiguity - Unclear policies/guidelines
Capacity_Limitation - Insufficient capacity/resources
Structural_Problem - Systemic/structural issues
External_Factor - Weather/market/external forces
Stakeholder_Conflict - Conflicting interests
Technical_Complexity - Complex technical requirements

Text: {text}

Respond with only the root cause."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_causes = ['Process_Inefficiency', 'Information_Gap', 'Policy_Ambiguity',
                          'Capacity_Limitation', 'Structural_Problem', 'External_Factor',
                          'Stakeholder_Conflict', 'Technical_Complexity']
            
            if response in valid_causes:
                return response
            else:
                return 'Process_Inefficiency'
        except:
            return 'Process_Inefficiency'
    
    def _get_solution_approach_category(self, text: str) -> str:
        """Categorize the most suitable solution approach"""
        prompt = f"""What solution approach is most suitable?

Administrative_Action - Administrative/bureaucratic solution
Policy_Change - Policy modification/new guidelines
Resource_Allocation - Budget/resource reallocation
Process_Redesign - Process improvement/reengineering
Stakeholder_Negotiation - Mediation/consensus building
Technical_Innovation - Technical/engineering solution
Legal_Resolution - Court/legal intervention
Time_Based_Solution - Wait for favorable conditions

Text: {text}

Respond with only the approach type."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_approaches = ['Administrative_Action', 'Policy_Change', 'Resource_Allocation',
                              'Process_Redesign', 'Stakeholder_Negotiation', 'Technical_Innovation',
                              'Legal_Resolution', 'Time_Based_Solution']
            
            if response in valid_approaches:
                return response
            else:
                return 'Administrative_Action'
        except:
            return 'Administrative_Action'
    
    def _get_issue_recurrence_pattern(self, text: str) -> str:
        """Analyze if this is a recurring type of issue"""
        prompt = f"""Is this a recurring/common type of infrastructure issue?

Common_Recurring - Very common, happens frequently
Sector_Specific - Common in this sector/type of project
Location_Specific - Specific to this location/region
Unique_OneOff - Unique situation, unlikely to repeat
Seasonal_Recurring - Happens seasonally/periodically

Text: {text}

Respond with only the pattern type."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_patterns = ['Common_Recurring', 'Sector_Specific', 'Location_Specific',
                            'Unique_OneOff', 'Seasonal_Recurring']
            
            if response in valid_patterns:
                return response
            else:
                return 'Common_Recurring'
        except:
            return 'Common_Recurring'
    
    def _get_stakeholder_involvement_pattern(self, text: str) -> str:
        """Analyze stakeholder involvement pattern"""
        prompt = f"""What is the stakeholder involvement pattern?

Single_Authority - One main decision maker
Hierarchical_Chain - Clear hierarchy, sequential approvals
Matrix_Coordination - Multiple parallel stakeholders
Network_Collaboration - Complex network of interdependent stakeholders
Adversarial_Relationship - Conflicting stakeholder interests

Text: {text}

Respond with only the pattern type."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_patterns = ['Single_Authority', 'Hierarchical_Chain', 'Matrix_Coordination',
                            'Network_Collaboration', 'Adversarial_Relationship']
            
            if response in valid_patterns:
                return response
            else:
                return 'Hierarchical_Chain'
        except:
            return 'Hierarchical_Chain'
    
    def _get_communication_urgency_level(self, text: str) -> str:
        """Extract communication urgency level from text tone"""
        prompt = f"""What is the urgency level reflected in this communication?

Routine - Normal administrative communication
Elevated - Some urgency, follow-up needed
High_Priority - High urgency, immediate attention needed
Crisis_Mode - Emergency situation, urgent intervention required

Text: {text}

Respond with only the urgency level."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_levels = ['Routine', 'Elevated', 'High_Priority', 'Crisis_Mode']
            
            if response in valid_levels:
                return response
            else:
                # Fallback
                text_lower = text.lower()
                urgency_score = sum(1 for word in self.urgency_keywords if word in text_lower)
                if urgency_score >= 3:
                    return 'Crisis_Mode'
                elif urgency_score >= 2:
                    return 'High_Priority'
                elif urgency_score >= 1:
                    return 'Elevated'
                else:
                    return 'Routine'
        except:
            return 'Routine'
    
    def _get_issue_evolution_stage(self, record: Dict[str, Any], text: str) -> str:
        """Determine what stage the issue is in its lifecycle"""
        prompt = f"""What stage is this issue in its evolution/lifecycle?

Initial_Identification - Issue just identified/raised
Analysis_Phase - Under investigation/study
Solution_Development - Solutions being developed/discussed
Implementation_Phase - Solution being implemented
Escalation_Phase - Being escalated to higher authority
Resolution_Phase - Near resolution/final steps
Monitoring_Phase - Being monitored for compliance

Text: {text}

Respond with only the stage."""
        
        try:
            response = self._call_llm_api(prompt).strip()
            valid_stages = ['Initial_Identification', 'Analysis_Phase', 'Solution_Development',
                          'Implementation_Phase', 'Escalation_Phase', 'Resolution_Phase', 'Monitoring_Phase']
            
            if response in valid_stages:
                return response
            else:
                # Fallback based on comments and decisions count
                comments_count = len(record.get('comments', []))
                decisions_count = len(record.get('decisions', []))
                
                if comments_count == 0 and decisions_count == 0:
                    return 'Initial_Identification'
                elif decisions_count == 0:
                    return 'Analysis_Phase'
                elif decisions_count >= 3:
                    return 'Implementation_Phase'
                else:
                    return 'Solution_Development'
        except:
            return 'Analysis_Phase'
    
    # =====================
    # UTILITY METHODS
    # =====================
    
    def _call_llm_api(self, prompt: str) -> str:
        """Call LLM API using the provided Airawat service"""
        headers = {
            "Authorization": f"Bearer {self.llm_token}",
            "Cookie": "SERVERID=api-manager",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "meta/llama-3.2-11b-vision-instruct",
            "messages": [{"role": "user", "content": prompt}],
            # "max_tokens": 50  # Short responses only
        }
        
        try:
            response = requests.post(self.llm_url, headers=headers, json=payload, verify=False)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
        except requests.Timeout:
            logger.error("LLM API timeout")
            return ""
        except requests.ConnectionError:
            logger.error("Unable to connect to LLM service")
            return ""
        except requests.HTTPError as e:
            logger.error(f"LLM HTTP error: {e.response.status_code}")
            return ""
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            logger.error(f"Invalid LLM response format: {e}")
            return ""
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            return ""
    
    def _safe_float(self, value) -> float:
        """Safely convert to float"""
        try:
            return float(value) if value is not None else 0.0
        except (ValueError, TypeError):
            return 0.0
    
    def _safe_int(self, value) -> int:
        """Safely convert to int"""
        try:
            return int(value) if value is not None else 0
        except (ValueError, TypeError):
            return 0
    
    def _parse_date(self, date_str) -> Optional[datetime]:
        """Parse date string"""
        if not date_str:
            return None
        try:
            # Handle multiple date formats
            for fmt in ['%d/%m/%Y %H:%M:%S', '%d/%m/%Y', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d']:
                try:
                    return datetime.strptime(date_str, fmt)
                except ValueError:
                    continue
        except:
            return None
        return None
    
    def _categorize_resolution_time(self, days: int) -> str:
        """Categorize resolution time"""
        if days <= 30:
            return 'Fast'
        elif days <= 90:
            return 'Medium'
        elif days <= 365:
            return 'Slow'
        else:
            return 'Very Slow'
    
    def _analyze_escalation_pattern(self, decisions: List[Dict]) -> str:
        """Analyze escalation pattern in meetings"""
        if not decisions:
            return 'None'
        
        # Check for escalation based on meeting chair hierarchy
        chair_hierarchy = {
            'secretary': 5,
            'joint secretary': 4, 
            'special secretary': 4,
            'additional secretary': 3,
            'director': 2,
            'deputy': 1
        }
        
        meeting_levels = []
        for decision in decisions:
            chair = decision.get('meetingChairedBy', '').lower()
            for level, score in chair_hierarchy.items():
                if level in chair:
                    meeting_levels.append(score)
                    break
        
        if not meeting_levels:
            return 'Unknown'
        elif len(set(meeting_levels)) == 1:
            return 'Stable'
        elif max(meeting_levels) > min(meeting_levels):
            return 'Escalated'
        else:
            return 'De-escalated'

    # =====================
    # MAIN PROCESSING METHOD
    # =====================
    
    def process_dataset(self, use_genai: bool = True) -> None:
        """Process the complete dataset with feature engineering using config paths"""
        logger.info("Starting enhanced feature engineering pipeline...")
        
        # Load merged dataset
        logger.info(f"Loading merged dataset from: {self.merged_issues_file}")
        try:
            with open(self.merged_issues_file, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
        except FileNotFoundError:
            logger.error(f"Merged issues file not found: {self.merged_issues_file}")
            logger.error("Please run preprocessing first to generate merged_issues.json")
            return
        except Exception as e:
            logger.error(f"Error loading merged dataset: {e}")
            return
        
        logger.info(f"Loaded {len(dataset)} records for feature engineering")
        
        enhanced_dataset = []
        
        for i, record in enumerate(dataset):
            try:

                logger.info(f"Processing record {i+1}/{len(dataset)}")
                
                # Extract traditional features
                traditional_features = self.extract_traditional_features(record)
                
                # Extract GenAI features (14 manual + clustering features) if enabled
                genai_features = {}
                if use_genai:
                    genai_features = self.extract_genai_features(record)
                
                # Combine all features with original record
                enhanced_record = record.copy()
                enhanced_record.update(traditional_features)
                enhanced_record.update(genai_features)
                enhanced_dataset.append(enhanced_record)

                # if i % 30 == 0:
                #     filename = f"data/features/all_issues_features_{i}.json"
                #     with open(filename, 'w', encoding='utf-8') as f:
                #         json.dump(enhanced_dataset, f, indent=2, ensure_ascii=False, default=str)
                #         enhanced_dataset = []

            
            except Exception as e:
                logger.error(f"Error processing record {i}: {e}")
                continue
        
        # Save all issues with features
        logger.info(f"Saving all issues with features to: {self.all_issues_features_file}")
        with open(self.all_issues_features_file, 'w', encoding='utf-8') as f:
            json.dump(enhanced_dataset, f, indent=2, ensure_ascii=False, default=str)
        
        # Separate resolved and open issues
        resolved_issues = []
        open_issues = []
        
        for record in enhanced_dataset:
            issue_resolved_date = record.get('issueResolvedDate')
            
            # Check if issue is resolved (has a non-null, non-empty resolved date)
            if issue_resolved_date and issue_resolved_date.strip() and issue_resolved_date.lower() not in ['null', 'none', '']:
                resolved_issues.append(record)
            else:
                open_issues.append(record)
        
        # Save resolved issues
        logger.info(f"Saving {len(resolved_issues)} resolved issues to: {self.resolved_issues_features_file}")
        with open(self.resolved_issues_features_file, 'w', encoding='utf-8') as f:
            json.dump(resolved_issues, f, indent=2, ensure_ascii=False, default=str)
        
        # Save open issues
        logger.info(f"Saving {len(open_issues)} open issues to: {self.open_issues_features_file}")
        with open(self.open_issues_features_file, 'w', encoding='utf-8') as f:
            json.dump(open_issues, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info("Feature engineering completed successfully!")
        logger.info(f"Total issues processed: {len(enhanced_dataset)}")
        logger.info(f"Resolved issues: {len(resolved_issues)}")
        logger.info(f"Open issues: {len(open_issues)}")
        
        # Print feature summary
        if enhanced_dataset:
            all_features = [k for k in enhanced_dataset[0].keys() if k.startswith('feat_')]
            traditional_feats = [k for k in all_features if not k.startswith('feat_manual_') and not k.startswith('feat_clustering_')]
            manual_feats = [k for k in all_features if k.startswith('feat_manual_')]
            clustering_feats = [k for k in all_features if k.startswith('feat_clustering_')]
            time_feats = [k for k in all_features if k.startswith('feat_diff_') or k.startswith('feat_delay_') or k.startswith('feat_time_') or k.startswith('feat_has_') or k.startswith('feat_is_')]
            
            logger.info(f"Added {len(traditional_feats)} traditional features")
            logger.info(f"Added {len(manual_feats)} manual features")
            logger.info(f"Added {len(clustering_feats)} clustering features")
            logger.info(f"Added {len(time_feats)} advanced time-based features")

# =====================
# MAIN EXECUTION FUNCTION
# =====================

def main():
    """Main function to run the feature engineering pipeline"""
    print("="*60)
    print("GATI SHAKTI ENHANCED FEATURE ENGINEERING PIPELINE")
    print("="*60)
    
    # Load configuration
    try:
        from config.settings import get_settings
        settings = get_settings()
        config = settings.config
    except ImportError:
        print("Error: Could not import config settings")
        print("Please ensure you're running from the correct directory with config module")
        return
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return
    
    # Initialize feature engineer with config
    feature_engineer = GatiShaktiFeatureEngineer(config=config, use_llm=True)
    
    # Process dataset using config paths
    print("Processing dataset using configuration paths...")
    print(f"Input: {feature_engineer.merged_issues_file}")
    print(f"Output directory: {feature_engineer.features_data_dir}")
    print(f"All issues: {feature_engineer.all_issues_features_file}")
    print(f"Resolved issues: {feature_engineer.resolved_issues_features_file}")
    print(f"Open issues: {feature_engineer.open_issues_features_file}")
    
    feature_engineer.process_dataset(use_genai=True)
    
    # Load and analyze the enhanced dataset
    try:
        with open(feature_engineer.all_issues_features_file, 'r') as f:
            enhanced_data = json.load(f)
        
        # Create DataFrame for analysis
        df = pd.DataFrame(enhanced_data)
        
        # Display feature summary
        traditional_features = [col for col in df.columns if col.startswith('feat_') and not col.startswith('feat_manual_') and not col.startswith('feat_clustering_') and not col.startswith('feat_diff_') and not col.startswith('feat_delay_') and not col.startswith('feat_time_') and not col.startswith('feat_has_') and not col.startswith('feat_is_')]
        manual_features = [col for col in df.columns if col.startswith('feat_manual_')]
        clustering_features = [col for col in df.columns if col.startswith('feat_clustering_')]
        time_features = [col for col in df.columns if col.startswith('feat_diff_') or col.startswith('feat_delay_') or col.startswith('feat_time_') or col.startswith('feat_has_') or col.startswith('feat_is_')]
        
        print("\n" + "="*60)
        print("DATASET SUMMARY")
        print("="*60)
        print(f"Total records: {len(df)}")
        print(f"Traditional features: {len(traditional_features)}")
        print(f"Manual features (14): {len(manual_features)}")
        print(f"Clustering features: {len(clustering_features)}")
        print(f"Advanced time features: {len(time_features)}")
        
        print(f"\nTraditional Features (first 10):")
        for i, feat in enumerate(traditional_features[:10], 1):
            print(f"  {i}. {feat}")
        if len(traditional_features) > 10:
            print(f"  ... and {len(traditional_features) - 10} more")
        
        print(f"\n14 Manual Features:")
        for i, feat in enumerate(manual_features, 1):
            print(f"  {i}. {feat}")
        
        print(f"\nClustering Features:")
        for i, feat in enumerate(clustering_features, 1):
            print(f"  {i}. {feat}")
        
        print(f"\nAdvanced Time Features:")
        for i, feat in enumerate(time_features, 1):
            print(f"  {i}. {feat}")
        
        # Feature distributions
        print("\n" + "="*60)
        print("SAMPLE FEATURE DISTRIBUTIONS")
        print("="*60)
        
        # Traditional features
        if 'feat_issue_category' in df.columns:
            print(f"Issue Categories:")
            print(df['feat_issue_category'].value_counts().head())
        
        # Manual features
        if 'feat_manual_issue_type' in df.columns:
            print(f"\nManual Issue Types:")
            print(df['feat_manual_issue_type'].value_counts())
        
        if 'feat_manual_stakeholder_complexity' in df.columns:
            print(f"\nStakeholder Complexity:")
            print(df['feat_manual_stakeholder_complexity'].value_counts())
        
        # Clustering features
        if 'feat_clustering_issue_pattern' in df.columns:
            print(f"\nIssue Patterns:")
            print(df['feat_clustering_issue_pattern'].value_counts())
        
        # Time features
        if 'feat_delay_severity' in df.columns:
            print(f"\nDelay Severity:")
            print(df['feat_delay_severity'].value_counts())
        
        if 'feat_has_delay' in df.columns:
            print(f"\nIssues with Delay:")
            print(df['feat_has_delay'].value_counts())
        
        if 'feat_is_overdue' in df.columns:
            print(f"\nOverdue Issues:")
            print(df['feat_is_overdue'].value_counts())
        
        print("\n" + "="*60)
        print("CLUSTERING READINESS REPORT")
        print("="*60)
        print(f" Total features for clustering: {len(manual_features) + len(clustering_features) + len(time_features)}")
        print(f" Manual categorization features: {len(manual_features)}")
        print(f" Pattern recognition features: {len(clustering_features)}")
        print(f" Advanced time-based features: {len(time_features)}")
        print(f" Traditional numerical features: {len([f for f in traditional_features if any(word in f for word in ['score', 'count', 'percent'])])}")
        
        print(f"\nSuggested Clustering Strategy:")
        print("1. Primary grouping using manual features (broad categories)")
        print("2. Sub-grouping using clustering features (specific patterns)")
        print("3. Time-based analysis using advanced time features (delay patterns)")
        print("4. Fine-tuning with traditional numerical features")
        print("5. Validate clusters using domain knowledge")
        
    except FileNotFoundError:
        print(f"Enhanced dataset not found at {feature_engineer.all_issues_features_file}")
        print("Please check if the processing completed successfully.")
    except Exception as e:
        print(f"Error analyzing enhanced dataset: {e}")



if __name__ == "__main__":
    main()