#!/usr/bin/env python3
"""
Database Schema Setup for PMG Issue AI
Creates the ml_results table with proper column structure
"""

import pymysql
import sys
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_ml_results_table(db_config):
    """
    Create the ml_results table with all required columns
    
    Args:
        db_config: Database configuration dictionary
    """
    
    # SQL to create the ml_results table
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS `ml_results` (
        `id` INT AUTO_INCREMENT PRIMARY KEY,
        `project_id` VARCHAR(100) NOT NULL,
        `issue_id` VARCHAR(100) NOT NULL,
        `short_description` TEXT,
        `long_description` LONGTEXT,
        `project_issue_class` VARCHAR(300),
        
        -- Similar Issue 1
        `similar_issue_1_project_id` VARCHAR(100),
        `similar_issue_1_issue_id` VARCHAR(100),
        `similar_issue_1_name` TEXT,
        `similar_issue_1_start_date` VARCHAR(50),
        `similar_issue_1_resolution_time` VARCHAR(50),
        
        -- Similar Issue 2
        `similar_issue_2_project_id` VARCHAR(100),
        `similar_issue_2_issue_id` VARCHAR(100),
        `similar_issue_2_name` TEXT,
        `similar_issue_2_start_date` VARCHAR(50),
        `similar_issue_2_resolution_time` VARCHAR(50),
        
        -- Similar Issue 3
        `similar_issue_3_project_id` VARCHAR(100),
        `similar_issue_3_issue_id` VARCHAR(100),
        `similar_issue_3_name` TEXT,
        `similar_issue_3_start_date` VARCHAR(50),
        `similar_issue_3_resolution_time` VARCHAR(50),
        
        -- AI Predictions
        `time_ai_predicted_timeline` VARCHAR(50),
        `issue_start_date` VARCHAR(50),
        `predicted_end_date` VARCHAR(50),
        `timeline_resolution_rationale` LONGTEXT,
        `immediate_next_steps` LONGTEXT,
        `learn_from_similar_issues` LONGTEXT,
        `strategic_best_practice` LONGTEXT,
        
        -- Metadata
        `ml_pipeline_version` VARCHAR(50) DEFAULT '1.0.0',
        `processing_status` VARCHAR(50) DEFAULT 'completed',
        `created_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
        
        -- Unique constraint to prevent duplicates
        UNIQUE KEY `unique_project_issue` (`project_id`, `issue_id`),
        
        -- Indexes for better performance
        INDEX `idx_project_id` (`project_id`),
        INDEX `idx_issue_id` (`issue_id`),
        INDEX `idx_created_at` (`created_at`),
        INDEX `idx_processing_status` (`processing_status`)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
    """
    
    try:
        # Connect to database
        connection = pymysql.connect(
            host=db_config['host'],
            port=db_config['port'],
            user=db_config['username'],
            password=db_config['password'],
            database=db_config['database'],
            charset='utf8mb4'
        )
        
        cursor = connection.cursor()
        
        # Execute table creation
        logger.info("Creating ml_results table...")
        cursor.execute(create_table_sql)
        
        # Verify table was created
        cursor.execute("DESCRIBE ml_results")
        columns = cursor.fetchall()
        
        logger.info(f"Table 'ml_results' created successfully with {len(columns)} columns:")
        for column in columns:
            logger.info(f"  - {column[0]} ({column[1]})")
        
        # Get table info
        cursor.execute("SELECT COUNT(*) FROM ml_results")
        row_count = cursor.fetchone()[0]
        logger.info(f"Current rows in table: {row_count}")
        
        connection.close()
        logger.info("Schema setup completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error creating table: {e}")
        return False

def verify_schema(db_config):
    """
    Verify the table schema is correct
    
    Args:
        db_config: Database configuration dictionary
    """
    try:
        connection = pymysql.connect(
            host=db_config['host'],
            port=db_config['port'],
            user=db_config['username'],
            password=db_config['password'],
            database=db_config['database'],
            charset='utf8mb4'
        )
        
        cursor = connection.cursor()
        
        # Check if table exists
        cursor.execute("SHOW TABLES LIKE 'ml_results'")
        if not cursor.fetchone():
            logger.error("Table 'ml_results' does not exist!")
            return False
        
        # Get table structure
        cursor.execute("DESCRIBE ml_results")
        columns = cursor.fetchall()
        
        expected_columns = [
            'id', 'project_id', 'issue_id', 'short_description', 'long_description', 
            'project_issue_class', 'similar_issue_1_project_id', 'similar_issue_1_issue_id',
            'similar_issue_1_name', 'similar_issue_1_start_date', 'similar_issue_1_resolution_time',
            'similar_issue_2_project_id', 'similar_issue_2_issue_id', 'similar_issue_2_name',
            'similar_issue_2_start_date', 'similar_issue_2_resolution_time', 'similar_issue_3_project_id',
            'similar_issue_3_issue_id', 'similar_issue_3_name', 'similar_issue_3_start_date',
            'similar_issue_3_resolution_time', 'time_ai_predicted_timeline', 'issue_start_date',
            'predicted_end_date', 'timeline_resolution_rationale', 'immediate_next_steps',
            'learn_from_similar_issues', 'strategic_best_practice', 'ml_pipeline_version',
            'processing_status', 'created_at', 'updated_at'
        ]
        
        actual_columns = [col[0] for col in columns]
        
        logger.info("Schema verification:")
        logger.info(f"Expected columns: {len(expected_columns)}")
        logger.info(f"Actual columns: {len(actual_columns)}")
        
        missing_columns = set(expected_columns) - set(actual_columns)
        extra_columns = set(actual_columns) - set(expected_columns)
        
        if missing_columns:
            logger.warning(f"Missing columns: {missing_columns}")
        
        if extra_columns:
            logger.info(f"Extra columns: {extra_columns}")
        
        if not missing_columns:
            logger.info(" Schema verification passed!")
            return True
        else:
            logger.error(" Schema verification failed!")
            return False
        
        connection.close()
        
    except Exception as e:
        logger.error(f"Error verifying schema: {e}")
        return False

def main():
    """Main function to setup database schema"""
    
    # Database configuration - UPDATE WITH YOUR CREDENTIALS
    db_config = {
        'host': 'app-m5large-db-instance.chmgaq2c6rvl.ap-south-1.rds.amazonaws.com',
        'port': 3306,
        'username': 'admin',  # UPDATE THIS
        'password': ']Xr<iuW4He<)[-ZN_3vFp<T:Q7$N',  # UPDATE THIS
        'database': 'pmg_issue_ai'
    }
    
    logger.info("="*60)
    logger.info("PMG ISSUE AI - DATABASE SCHEMA SETUP")
    logger.info("="*60)
    
    try:
        # Test connection first
        logger.info("Testing database connection...")
        connection = pymysql.connect(
            host=db_config['host'],
            port=db_config['port'],
            user=db_config['username'],
            password=db_config['password'],
            database=db_config['database'],
            charset='utf8mb4'
        )
        connection.close()
        logger.info(" Database connection successful!")
        
        # Create table schema
        if create_ml_results_table(db_config):
            logger.info(" Table creation successful!")
            
            # Verify schema
            if verify_schema(db_config):
                logger.info(" Schema verification successful!")
                logger.info("="*60)
                logger.info("DATABASE SCHEMA SETUP COMPLETED!")
                logger.info("You can now run the database writer to insert data.")
                logger.info("="*60)
                return 0
            else:
                logger.error(" Schema verification failed!")
                return 1
        else:
            logger.error(" Table creation failed!")
            return 1
            
    except Exception as e:
        logger.error(f" Setup failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())