import streamlit as st
import pandas as pd
from utils.ai_assistant import AIAssistant
from utils.data_processor import DataProcessor
import os

# Page configuration
st.set_page_config(
    page_title="🚀 AI Data Science Platform",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'ai_assistant' not in st.session_state:
    st.session_state.ai_assistant = AIAssistant()
if 'data_processor' not in st.session_state:
    st.session_state.data_processor = DataProcessor()

# Main page
def main():
    st.title("🚀 AI-Powered Data Science Platform")
    st.markdown("### Welcome to your intelligent data analysis companion! 🎯")
    
    # Welcome message with emojis
    st.info("""
    🎉 **Welcome to the AI Data Science Platform!** 
    
    This platform provides end-to-end data science capabilities:
    - 📊 **Data Upload**: CSV, Excel, and SQL database connections
    - 🤖 **SQL Assistant**: AI-powered query generation and optimization
    - 💬 **AI Chat**: Natural language data analysis
    - 📈 **Analytics**: Automated insights and visualizations
    - 🧠 **ML Models**: Intelligent model suggestions and training
    - 📋 **Reports**: Professional reports and dashboards
    """)
    
    # Quick start guide
    st.markdown("## 🚀 Quick Start Guide")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 1️⃣ Upload Data
        - 📁 Upload CSV/Excel files
        - 🔗 Connect to SQL databases
        - 🔍 Automatic data analysis
        """)
    
    with col2:
        st.markdown("""
        ### 2️⃣ Analyze & Chat
        - 🤖 AI SQL query assistance
        - 💬 Natural language queries
        - 📊 Interactive visualizations
        """)
    
    with col3:
        st.markdown("""
        ### 3️⃣ Generate Insights
        - 🧠 ML model recommendations
        - 📈 Advanced analytics
        - 📋 Professional reports
        """)
    
    # Current data status
    if st.session_state.data is not None:
        st.success(f"✅ **Data Loaded**: {st.session_state.data.shape[0]} rows × {st.session_state.data.shape[1]} columns")
        
        # Quick data preview
        st.markdown("### 👀 Quick Data Preview")
        st.dataframe(st.session_state.data.head(), use_container_width=True)
        
        # Data summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Rows", f"{st.session_state.data.shape[0]:,}")
        with col2:
            st.metric("📋 Total Columns", st.session_state.data.shape[1])
        with col3:
            st.metric("❓ Missing Values", st.session_state.data.isnull().sum().sum())
        with col4:
            st.metric("🔢 Numeric Columns", len(st.session_state.data.select_dtypes(include=['number']).columns))
    else:
        st.warning("📤 No data loaded yet. Please upload data or connect to a database to get started!")
    
    # Feature highlights
    st.markdown("## ✨ Platform Features")
    
    features = [
        ("🤖", "AI SQL Assistant", "Generate, optimize, and debug SQL queries with AI"),
        ("💬", "Natural Language Chat", "Ask questions about your data in plain English"),
        ("📊", "Smart Analytics", "Automated insights and pattern recognition"),
        ("🧠", "ML Recommendations", "Intelligent model suggestions based on your data"),
        ("📈", "Interactive Visualizations", "Dynamic charts and dashboards"),
        ("📋", "Professional Reports", "Export-ready PDF reports and Excel dashboards")
    ]
    
    for i in range(0, len(features), 2):
        col1, col2 = st.columns(2)
        
        with col1:
            emoji, title, desc = features[i]
            st.markdown(f"""
            <div style="padding: 20px; border-radius: 10px; background-color: #f0f2f6; margin: 10px 0;">
                <h4>{emoji} {title}</h4>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
        
        if i + 1 < len(features):
            with col2:
                emoji, title, desc = features[i + 1]
                st.markdown(f"""
                <div style="padding: 20px; border-radius: 10px; background-color: #f0f2f6; margin: 10px 0;">
                    <h4>{emoji} {title}</h4>
                    <p>{desc}</p>
                </div>
                """, unsafe_allow_html=True)

    # Tips and shortcuts
    with st.expander("💡 Tips & Shortcuts"):
        st.markdown("""
        - **🔥 Pro Tip**: Use the AI Chat to ask complex questions like "What are the top 5 performing segments?"
        - **⚡ Quick Analysis**: Upload your data and let AI suggest the best analysis approaches
        - **🎯 Smart Queries**: The SQL Assistant can convert your natural language to optimized SQL
        - **📊 Auto-Insights**: The platform automatically detects data patterns and suggests visualizations
        - **🚀 Export Ready**: Generate professional reports with one click
        """)

if __name__ == "__main__":
    main()
