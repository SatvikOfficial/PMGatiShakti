# PMG ML Models

This repository contains the PMG ML Models project, a comprehensive machine learning pipeline for analyzing and predicting infrastructure project issues.

## Project Structure

The project is organized into three main modules:

```
pmg_ml_models/
├── venv/                    # Virtual environment
├── src/                     # Source code
│   ├── issue-ai/           # Issue AI module - ML pipeline for issue analysis
│   ├── conversational-ai/  # Conversational AI module
│   └── project-ai/         # Project AI module
├── requirements.txt         # Package dependencies
└── README.md               # This file
```

## Modules

### 1. Issue AI (`src/issue-ai/`)
Complete ML pipeline for analyzing PMG infrastructure project issues, including:
- Data fetching and preprocessing
- Feature engineering
- Embedding generation
- Issue description and classification
- Similar issues identification
- Timeline prediction
- Action recommendations

**See [Issue AI README](src/issue-ai/README.md) for detailed documentation.**

### 2. Conversational AI (`src/conversational-ai/`)
AI-powered conversational interface for interacting with PMG data.

### 3. Project AI (`src/project-ai/`)
Machine learning models for project-level analysis and predictions.

## Setup

### Prerequisites
- Python 3.11.9
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd pmg_ml_models
   ```

2. **Create and activate virtual environment**

   **Windows Command Prompt:**
   ```cmd
   venv\Scripts\activate.bat
   ```

   **Windows PowerShell:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install module-specific dependencies** (if needed)
   ```bash
   # For Issue AI module
   pip install -r src/issue-ai/requirements.txt
   ```

## Usage

Navigate to the specific module directory for usage instructions:

- **Issue AI**: See [Issue AI README](src/issue-ai/README.md)
- **Conversational AI**: See module-specific documentation
- **Project AI**: See module-specific documentation

## Key Dependencies

### Core Data Science
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning library
- `scipy` - Scientific computing


### Database
- `pymysql` - MySQL database connector
- `sqlalchemy` - SQL toolkit and ORM

## Deactivating Virtual Environment

To deactivate the virtual environment:
```bash
deactivate
```

## Support

For issues specific to individual modules, refer to their respective README files.