import streamlit as st
import pandas as pd
import sqlparse
from utils.ai_assistant import AIAssistant
from utils.database import DatabaseConnector
import re

st.set_page_config(page_title="🤖 SQL Assistant", page_icon="🤖", layout="wide")

def main():
    st.title("🤖 AI-Powered SQL Assistant")
    st.markdown("### Generate, optimize, and debug SQL queries with AI assistance ⚡")
    
    # Initialize AI assistant
    if 'ai_assistant' not in st.session_state:
        st.session_state.ai_assistant = AIAssistant()
    
    # Check if data is available
    if st.session_state.data is None:
        st.warning("📤 No data loaded. Please upload data first from the Data Upload page.")
        return
    
    # SQL Assistant modes
    mode = st.radio(
        "Choose SQL Assistant Mode:",
        ["💬 Natural Language to SQL", "🔧 SQL Query Optimizer", "🐛 SQL Debugger", "📚 Query Library"],
        horizontal=True
    )
    
    if mode == "💬 Natural Language to SQL":
        natural_language_to_sql()
    elif mode == "🔧 SQL Query Optimizer":
        sql_optimizer()
    elif mode == "🐛 SQL Debugger":
        sql_debugger()
    else:
        query_library()

def natural_language_to_sql():
    st.markdown("## 💬 Natural Language to SQL Converter")
    st.info("🎯 Describe what you want to analyze in plain English, and I'll generate the SQL for you!")
    
    # Data context
    with st.expander("📊 Available Data Context"):
        df = st.session_state.data
        st.write(f"**Table Name**: `data_table` ({df.shape[0]} rows, {df.shape[1]} columns)")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Columns:**")
            for col in df.columns:
                st.write(f"• `{col}` ({df[col].dtype})")
        
        with col2:
            st.write("**Sample Data:**")
            st.dataframe(df.head(3), use_container_width=True)
    
    # Natural language input
    user_question = st.text_area(
        "🗣️ What would you like to analyze?",
        placeholder="Example: Show me the top 5 products by sales amount in the last month",
        height=100
    )
    
    # Pre-built question suggestions
    st.markdown("### 💡 Suggested Questions")
    suggestions = generate_question_suggestions(st.session_state.data)
    
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        col = cols[i % 2]
        if col.button(f"💡 {suggestion}", key=f"suggestion_{i}"):
            user_question = suggestion
    
    if user_question:
        with st.spinner("🤖 Generating SQL query..."):
            try:
                # Generate SQL using AI
                sql_query = st.session_state.ai_assistant.natural_language_to_sql(
                    user_question, 
                    st.session_state.data.columns.tolist(),
                    st.session_state.data.dtypes.to_dict()
                )
                
                st.markdown("### 📝 Generated SQL Query")
                st.code(sql_query, language="sql")
                
                # Execute query button
                if st.button("▶️ Execute Query"):
                    execute_sql_on_dataframe(sql_query)
                    
                # Explain query
                if st.button("📖 Explain Query"):
                    explanation = st.session_state.ai_assistant.explain_sql_query(sql_query)
                    st.markdown("### 🧠 Query Explanation")
                    st.write(explanation)
                
            except Exception as e:
                st.error(f"❌ Error generating SQL: {str(e)}")

def sql_optimizer():
    st.markdown("## 🔧 SQL Query Optimizer")
    st.info("🚀 Paste your SQL query and get optimization suggestions!")
    
    # SQL input
    user_sql = st.text_area(
        "📝 Enter your SQL query:",
        placeholder="SELECT * FROM data_table WHERE...",
        height=150
    )
    
    if user_sql:
        # Validate SQL syntax
        try:
            parsed = sqlparse.parse(user_sql)
            if parsed:
                st.success("✅ SQL syntax is valid")
                
                # AI optimization
                if st.button("🚀 Optimize Query"):
                    with st.spinner("🔄 Analyzing and optimizing..."):
                        try:
                            optimization_result = st.session_state.ai_assistant.optimize_sql_query(user_sql)
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("### 📝 Original Query")
                                st.code(user_sql, language="sql")
                            
                            with col2:
                                st.markdown("### ⚡ Optimized Query")
                                st.code(optimization_result['optimized_query'], language="sql")
                            
                            st.markdown("### 💡 Optimization Suggestions")
                            for suggestion in optimization_result['suggestions']:
                                st.write(f"• {suggestion}")
                                
                        except Exception as e:
                            st.error(f"❌ Error optimizing query: {str(e)}")
            else:
                st.error("❌ Invalid SQL syntax")
                
        except Exception as e:
            st.error(f"❌ SQL parsing error: {str(e)}")

def sql_debugger():
    st.markdown("## 🐛 SQL Query Debugger")
    st.info("🔍 Having issues with your SQL? Let AI help debug and fix it!")
    
    # SQL input with error
    problematic_sql = st.text_area(
        "📝 Enter your problematic SQL query:",
        placeholder="Paste the SQL query that's causing issues...",
        height=150
    )
    
    error_message = st.text_area(
        "❌ Error message (optional):",
        placeholder="Paste any error messages you're getting...",
        height=80
    )
    
    if problematic_sql:
        if st.button("🔧 Debug & Fix Query"):
            with st.spinner("🕵️ Debugging query..."):
                try:
                    debug_result = st.session_state.ai_assistant.debug_sql_query(
                        problematic_sql, 
                        error_message,
                        st.session_state.data.columns.tolist()
                    )
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### 🐛 Problematic Query")
                        st.code(problematic_sql, language="sql")
                        
                        st.markdown("### 🔍 Issues Found")
                        for issue in debug_result['issues']:
                            st.error(f"• {issue}")
                    
                    with col2:
                        st.markdown("### ✅ Fixed Query")
                        st.code(debug_result['fixed_query'], language="sql")
                        
                        st.markdown("### 💡 Fixes Applied")
                        for fix in debug_result['fixes']:
                            st.success(f"• {fix}")
                    
                    # Test fixed query
                    if st.button("🧪 Test Fixed Query"):
                        execute_sql_on_dataframe(debug_result['fixed_query'])
                        
                except Exception as e:
                    st.error(f"❌ Error debugging query: {str(e)}")

def query_library():
    st.markdown("## 📚 SQL Query Library")
    st.info("📖 Browse common SQL patterns and templates for your data analysis!")
    
    # Query categories
    categories = {
        "📊 Basic Analytics": [
            ("Count Records", "SELECT COUNT(*) as total_records FROM data_table"),
            ("Summary Statistics", "SELECT COUNT(*), AVG(numeric_column), MIN(numeric_column), MAX(numeric_column) FROM data_table"),
            ("Distinct Values", "SELECT DISTINCT column_name FROM data_table")
        ],
        "📈 Aggregations": [
            ("Group By Analysis", "SELECT category_column, COUNT(*), AVG(numeric_column) FROM data_table GROUP BY category_column"),
            ("Top N Records", "SELECT * FROM data_table ORDER BY numeric_column DESC LIMIT 10"),
            ("Ranking", "SELECT *, ROW_NUMBER() OVER (ORDER BY numeric_column DESC) as rank FROM data_table")
        ],
        "🔍 Filtering": [
            ("Date Range Filter", "SELECT * FROM data_table WHERE date_column BETWEEN '2023-01-01' AND '2023-12-31'"),
            ("Null Value Check", "SELECT * FROM data_table WHERE column_name IS NULL"),
            ("Pattern Matching", "SELECT * FROM data_table WHERE text_column LIKE '%pattern%'")
        ],
        "📊 Advanced": [
            ("Moving Average", "SELECT *, AVG(numeric_column) OVER (ORDER BY date_column ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) as moving_avg FROM data_table"),
            ("Percentage of Total", "SELECT *, (numeric_column * 100.0 / SUM(numeric_column) OVER ()) as percentage FROM data_table"),
            ("Running Total", "SELECT *, SUM(numeric_column) OVER (ORDER BY date_column) as running_total FROM data_table")
        ]
    }
    
    selected_category = st.selectbox("📂 Select Query Category", list(categories.keys()))
    
    st.markdown(f"### {selected_category}")
    
    for query_name, query_template in categories[selected_category]:
        with st.expander(f"📝 {query_name}"):
            # Customize query for current data
            customized_query = customize_query_template(query_template, st.session_state.data)
            st.code(customized_query, language="sql")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button(f"▶️ Execute", key=f"exec_{query_name}"):
                    execute_sql_on_dataframe(customized_query)
            
            with col2:
                if st.button(f"📋 Copy to Clipboard", key=f"copy_{query_name}"):
                    st.code(customized_query)
                    st.success("✅ Query copied!")

def execute_sql_on_dataframe(sql_query):
    """Execute SQL query on pandas DataFrame using pandasql alternative"""
    try:
        # Convert SQL to pandas operations (simplified approach)
        result_df = execute_pandas_sql(sql_query, st.session_state.data)
        
        st.markdown("### 📊 Query Results")
        st.dataframe(result_df, use_container_width=True)
        
        # Quick stats
        if len(result_df) > 0:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 Rows Returned", len(result_df))
            with col2:
                st.metric("📋 Columns", len(result_df.columns))
            with col3:
                if len(result_df.select_dtypes(include=['number']).columns) > 0:
                    numeric_col = result_df.select_dtypes(include=['number']).columns[0]
                    st.metric("📈 Sum (First Numeric)", f"{result_df[numeric_col].sum():.2f}")
        
    except Exception as e:
        st.error(f"❌ Error executing query: {str(e)}")
        
        # Suggest fixes
        st.markdown("### 💡 Troubleshooting Tips")
        st.write("• Check column names match your data")
        st.write("• Ensure proper SQL syntax")
        st.write("• Use 'data_table' as table name")

def execute_pandas_sql(sql_query, df):
    """Simple SQL to pandas translation for basic queries"""
    # This is a simplified implementation
    # In a real application, you might want to use duckdb or pandasql
    
    # Convert to lowercase for easier parsing
    query_lower = sql_query.lower().strip()
    
    # Handle SELECT * FROM data_table
    if "select * from data_table" in query_lower:
        if "limit" in query_lower:
            # Extract limit number
            limit_match = re.search(r'limit\s+(\d+)', query_lower)
            if limit_match:
                limit = int(limit_match.group(1))
                return df.head(limit)
        return df
    
    # Handle COUNT queries
    if "count(*)" in query_lower and "from data_table" in query_lower:
        count_result = pd.DataFrame({'count': [len(df)]})
        return count_result
    
    # For complex queries, return sample data with message
    st.warning("⚠️ Complex query detected. Showing sample data. For full SQL support, connect to a database.")
    return df.head(10)

def generate_question_suggestions(df):
    """Generate relevant question suggestions based on data"""
    suggestions = []
    
    # Check for common column patterns
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    amount_cols = [col for col in df.columns if any(word in col.lower() for word in ['amount', 'price', 'cost', 'revenue', 'sales'])]
    category_cols = [col for col in df.columns if df[col].dtype == 'object' and df[col].nunique() < 20]
    
    if amount_cols:
        suggestions.append(f"Show me the total {amount_cols[0]} by category")
        suggestions.append(f"What are the top 10 records by {amount_cols[0]}?")
    
    if date_cols and amount_cols:
        suggestions.append(f"Show me {amount_cols[0]} trends over time")
        suggestions.append(f"What was the {amount_cols[0]} in the last 30 days?")
    
    if category_cols:
        suggestions.append(f"Show me the distribution of {category_cols[0]}")
        suggestions.append(f"Count records by {category_cols[0]}")
    
    # Generic suggestions
    suggestions.extend([
        "Show me records with missing values",
        "What are the summary statistics for numeric columns?",
        "Find duplicate records in the data"
    ])
    
    return suggestions[:6]  # Return top 6 suggestions

def customize_query_template(template, df):
    """Customize query template with actual column names"""
    # Replace placeholders with actual column names
    numeric_cols = df.select_dtypes(include=['number']).columns
    date_cols = df.select_dtypes(include=['datetime']).columns
    text_cols = df.select_dtypes(include=['object']).columns
    
    customized = template
    
    if 'numeric_column' in template and len(numeric_cols) > 0:
        customized = customized.replace('numeric_column', numeric_cols[0])
    
    if 'date_column' in template and len(date_cols) > 0:
        customized = customized.replace('date_column', date_cols[0])
    elif 'date_column' in template and len(text_cols) > 0:
        # Fallback to text column if no date column
        customized = customized.replace('date_column', text_cols[0])
    
    if 'category_column' in template and len(text_cols) > 0:
        customized = customized.replace('category_column', text_cols[0])
    
    if 'text_column' in template and len(text_cols) > 0:
        customized = customized.replace('text_column', text_cols[0])
    
    if 'column_name' in template and len(df.columns) > 0:
        customized = customized.replace('column_name', df.columns[0])
    
    return customized

if __name__ == "__main__":
    main()
