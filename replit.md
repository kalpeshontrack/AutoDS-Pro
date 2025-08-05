# Overview

The AI-Powered Data Science Platform is a comprehensive Streamlit-based web application that provides end-to-end data science capabilities. The platform combines automated data processing, AI-powered SQL assistance, machine learning model training, and professional report generation into a unified interface. It's designed to democratize data science by allowing users to perform complex analytics tasks through natural language interactions and intelligent automation.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit multi-page application with sidebar navigation
- **UI Design**: Wide layout with emoji-enhanced interface for improved user experience
- **State Management**: Session state for maintaining data, AI assistant, and component instances across pages
- **Page Structure**: Modular page design with six main sections (Data Upload, SQL Assistant, AI Chat, Analytics, ML Models, Reports)

## Backend Architecture
- **Core Components**: Utility modules organized by functionality (AI, data processing, ML, visualization, reporting, database)
- **Data Processing**: Centralized DataProcessor class handling data cleaning, transformation, and analysis
- **AI Integration**: OpenAI GPT-4o model integration for natural language processing and SQL generation
- **ML Engine**: Comprehensive machine learning pipeline with automated model selection and training
- **Visualization Engine**: Plotly-based interactive charting with multiple color palettes and chart types

## Data Storage Solutions
- **Primary Storage**: Session-based data storage for uploaded files
- **Database Connectivity**: Multi-database support (PostgreSQL, MySQL, SQLite) through SQLAlchemy
- **File Formats**: CSV and Excel file upload capabilities
- **Environment Configuration**: Database connection via environment variables (DATABASE_URL, PGHOST, etc.)

## Authentication and Authorization
- **API Security**: OpenAI API key management through environment variables
- **Database Security**: Secure database connections with credential management
- **No User Authentication**: Single-user application design without user management system

# External Dependencies

## AI Services
- **OpenAI API**: GPT-4o model for natural language processing, SQL generation, and data insights
- **API Key Management**: Environment variable-based configuration (OPENAI_API_KEY)

## Database Systems
- **PostgreSQL**: Primary database support with psycopg2 driver
- **MySQL**: Secondary database support with pymysql driver  
- **SQLite**: Local database support for development and testing
- **SQLAlchemy**: Database abstraction layer for unified database operations

## Machine Learning Libraries
- **Core ML**: scikit-learn for model training, preprocessing, and evaluation
- **Optional Enhanced ML**: XGBoost for gradient boosting (optional dependency)
- **Model Interpretation**: SHAP for explainable AI features (optional dependency)
- **Feature Engineering**: Automated feature selection and preprocessing pipelines

## Visualization and Reporting
- **Interactive Charts**: Plotly Express and Graph Objects for dynamic visualizations
- **PDF Generation**: ReportLab for professional PDF report creation (optional)
- **Excel Reports**: openpyxl for advanced Excel report generation (optional)
- **PowerPoint**: python-pptx for presentation generation (optional)

## Data Processing
- **Core Data**: pandas and numpy for data manipulation and analysis
- **Scientific Computing**: scipy for statistical operations
- **Web Framework**: Streamlit for the entire user interface and application framework

## Development Tools
- **Package Management**: joblib for model serialization and persistence
- **Environment Configuration**: os module for environment variable management
- **Error Handling**: Comprehensive exception handling with graceful degradation for optional dependencies