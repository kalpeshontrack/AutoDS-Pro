import streamlit as st
import pandas as pd
import numpy as np
from utils.database import DatabaseConnector
from utils.data_processor import DataProcessor
import io

st.set_page_config(page_title="📊 Data Upload", page_icon="📊", layout="wide")

def main():
    st.title("📊 Data Upload & Connection")
    st.markdown("### Upload your data or connect to databases 🔗")
    
    # Initialize components
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
    
    # Upload method selection
    upload_method = st.radio(
        "Choose your data source:",
        ["📁 File Upload (CSV/Excel)", "🗄️ Database Connection", "🔗 Sample Data"],
        horizontal=True
    )
    
    if upload_method == "📁 File Upload (CSV/Excel)":
        handle_file_upload()
    elif upload_method == "🗄️ Database Connection":
        handle_database_connection()
    else:
        handle_sample_data()

def handle_file_upload():
    st.markdown("## 📁 File Upload")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=['csv', 'xlsx', 'xls'],
        help="Upload your CSV or Excel file for analysis"
    )
    
    if uploaded_file is not None:
        try:
            # Determine file type and read accordingly
            if uploaded_file.name.endswith('.csv'):
                # CSV upload options
                col1, col2 = st.columns(2)
                with col1:
                    separator = st.selectbox("Separator", [',', ';', '\t', '|'], index=0)
                with col2:
                    encoding = st.selectbox("Encoding", ['utf-8', 'latin-1', 'cp1252'], index=0)
                
                df = pd.read_csv(uploaded_file, sep=separator, encoding=encoding)
            else:
                # Excel upload options
                excel_file = pd.ExcelFile(uploaded_file)
                sheet_names = excel_file.sheet_names
                
                if len(sheet_names) > 1:
                    selected_sheet = st.selectbox("Select sheet", sheet_names)
                else:
                    selected_sheet = sheet_names[0]
                
                df = pd.read_excel(uploaded_file, sheet_name=selected_sheet)
            
            # Store data and process
            st.session_state.data = df
            display_data_analysis(df)
            
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")

def handle_database_connection():
    st.markdown("## 🗄️ Database Connection")
    
    # Database connection form
    with st.form("database_connection"):
        col1, col2 = st.columns(2)
        
        with col1:
            db_type = st.selectbox("Database Type", ["PostgreSQL", "MySQL", "SQLite"])
            host = st.text_input("Host", value="localhost")
            port = st.number_input("Port", value=5432 if db_type == "PostgreSQL" else 3306)
        
        with col2:
            database = st.text_input("Database Name")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
        
        # Environment variables option
        use_env = st.checkbox("🔧 Use environment variables", help="Use DATABASE_URL or individual env vars")
        
        submitted = st.form_submit_button("🔗 Connect")
        
        if submitted:
            try:
                db_connector = DatabaseConnector()
                
                if use_env:
                    connection = db_connector.connect_from_env()
                else:
                    connection = db_connector.connect(
                        db_type=db_type.lower(),
                        host=host,
                        port=port,
                        database=database,
                        username=username,
                        password=password
                    )
                
                if connection:
                    st.success("✅ Connected successfully!")
                    
                    # Get table list
                    tables = db_connector.get_tables()
                    if tables:
                        selected_table = st.selectbox("Select table to analyze", tables)
                        
                        if st.button("📊 Load Table Data"):
                            df = db_connector.get_table_data(selected_table)
                            st.session_state.data = df
                            display_data_analysis(df)
                    else:
                        st.warning("⚠️ No tables found in the database")
                        
            except Exception as e:
                st.error(f"❌ Connection failed: {str(e)}")

def handle_sample_data():
    st.markdown("## 🔗 Sample Datasets")
    st.info("Select a sample dataset to explore the platform features")
    
    sample_datasets = {
        "📈 Sales Data": generate_sales_data,
        "👥 HR Analytics": generate_hr_data,
        "🏢 Startup Funding": generate_startup_data,
        "🛒 E-commerce": generate_ecommerce_data
    }
    
    selected_sample = st.selectbox("Choose sample dataset", list(sample_datasets.keys()))
    
    if st.button("🚀 Load Sample Data"):
        df = sample_datasets[selected_sample]()
        st.session_state.data = df
        st.success(f"✅ Loaded {selected_sample} successfully!")
        display_data_analysis(df)

def display_data_analysis(df):
    st.markdown("## 🔍 Data Analysis")
    
    # Basic information
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("📋 Total Columns", df.shape[1])
    with col3:
        st.metric("❓ Missing Values", df.isnull().sum().sum())
    with col4:
        memory_usage = df.memory_usage(deep=True).sum() / 1024**2
        st.metric("💾 Memory (MB)", f"{memory_usage:.2f}")
    
    # Data preview
    st.markdown("### 👀 Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Data types and statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Data Types")
        dtype_df = pd.DataFrame({
            'Column': df.columns,
            'Type': df.dtypes.astype(str),
            'Non-Null': df.count(),
            'Null %': (df.isnull().sum() / len(df) * 100).round(2)
        })
        st.dataframe(dtype_df, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 Numeric Summary")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            st.dataframe(df[numeric_cols].describe(), use_container_width=True)
        else:
            st.info("No numeric columns found")
    
    # AI-powered insights
    if st.button("🤖 Generate AI Insights"):
        with st.spinner("🔄 Analyzing data with AI..."):
            insights = st.session_state.data_processor.generate_insights(df)
            
            st.markdown("### 🧠 AI-Generated Insights")
            for insight in insights:
                st.write(f"• {insight}")
    
    # Data cleaning suggestions
    st.markdown("### 🧹 Data Cleaning Suggestions")
    
    cleaning_suggestions = st.session_state.data_processor.get_cleaning_suggestions(df)
    
    for suggestion in cleaning_suggestions:
        if st.button(f"✨ {suggestion['action']}", key=suggestion['key']):
            cleaned_df = st.session_state.data_processor.apply_cleaning(df, suggestion)
            st.session_state.data = cleaned_df
            st.success(f"✅ Applied: {suggestion['action']}")
            st.rerun()

def generate_sales_data():
    """Generate sample sales data"""
    np.random.seed(42)
    n_records = 1000
    
    return pd.DataFrame({
        'date': pd.date_range('2023-01-01', periods=n_records, freq='D'),
        'product': np.random.choice(['Product A', 'Product B', 'Product C', 'Product D'], n_records),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_records),
        'sales_amount': np.random.normal(1000, 300, n_records).round(2),
        'quantity': np.random.poisson(10, n_records),
        'customer_type': np.random.choice(['New', 'Returning'], n_records),
        'sales_rep': np.random.choice(['John', 'Sarah', 'Mike', 'Lisa'], n_records)
    })

def generate_hr_data():
    """Generate sample HR data"""
    np.random.seed(42)
    n_records = 500
    
    return pd.DataFrame({
        'employee_id': range(1, n_records + 1),
        'department': np.random.choice(['Engineering', 'Sales', 'Marketing', 'HR', 'Finance'], n_records),
        'position': np.random.choice(['Junior', 'Senior', 'Manager', 'Director'], n_records),
        'salary': np.random.normal(70000, 20000, n_records).round(0),
        'years_experience': np.random.exponential(3, n_records).round(1),
        'performance_rating': np.random.choice([1, 2, 3, 4, 5], n_records),
        'location': np.random.choice(['New York', 'San Francisco', 'Chicago', 'Austin'], n_records),
        'hire_date': pd.date_range('2018-01-01', '2023-12-31', periods=n_records)
    })

def generate_startup_data():
    """Generate sample startup funding data"""
    np.random.seed(42)
    n_records = 300
    
    return pd.DataFrame({
        'company_name': [f'Startup_{i}' for i in range(1, n_records + 1)],
        'sector': np.random.choice(['Tech', 'Healthcare', 'Finance', 'E-commerce', 'AI/ML'], n_records),
        'funding_stage': np.random.choice(['Seed', 'Series A', 'Series B', 'Series C'], n_records),
        'funding_amount': np.random.exponential(5000000, n_records).round(0),
        'investor_count': np.random.poisson(3, n_records),
        'city': np.random.choice(['San Francisco', 'New York', 'Boston', 'Austin', 'Seattle'], n_records),
        'founding_year': np.random.choice(range(2015, 2024), n_records),
        'employee_count': np.random.exponential(50, n_records).round(0)
    })

def generate_ecommerce_data():
    """Generate sample e-commerce data"""
    np.random.seed(42)
    n_records = 800
    
    return pd.DataFrame({
        'order_id': range(1, n_records + 1),
        'customer_id': np.random.randint(1, 200, n_records),
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], n_records),
        'order_value': np.random.exponential(100, n_records).round(2),
        'discount': np.random.exponential(10, n_records).round(2),
        'shipping_cost': np.random.normal(15, 5, n_records).round(2),
        'payment_method': np.random.choice(['Credit Card', 'PayPal', 'Bank Transfer'], n_records),
        'order_date': pd.date_range('2023-01-01', periods=n_records, freq='6H'),
        'delivery_days': np.random.gamma(2, 2, n_records).round(0)
    })

if __name__ == "__main__":
    main()
