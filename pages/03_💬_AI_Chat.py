import streamlit as st
from utils.ai_assistant import AIAssistant
import pandas as pd
import json

st.set_page_config(page_title="💬 AI Chat", page_icon="💬", layout="wide")

def main():
    st.title("💬 AI Data Science Chat")
    st.markdown("### Ask me anything about your data! 🤖✨")
    
    # Initialize AI assistant and chat history
    if 'ai_assistant' not in st.session_state:
        st.session_state.ai_assistant = AIAssistant()
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Check if data is available
    if st.session_state.data is None:
        st.warning("📤 No data loaded. Please upload data first from the Data Upload page.")
        return
    
    # Data context sidebar
    with st.sidebar:
        st.markdown("### 📊 Data Context")
        df = st.session_state.data
        st.write(f"**Dataset**: {df.shape[0]} rows × {df.shape[1]} columns")
        
        # Quick data overview
        with st.expander("📋 Column Overview"):
            for col in df.columns:
                col_type = str(df[col].dtype)
                null_count = df[col].isnull().sum()
                st.write(f"• **{col}** ({col_type})")
                if null_count > 0:
                    st.write(f"  ❓ {null_count} null values")
        
        # Quick actions
        st.markdown("### ⚡ Quick Actions")
        if st.button("🔄 Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        
        if st.button("📊 Data Summary"):
            add_to_chat("Give me a comprehensive summary of my dataset", "user")
            generate_ai_response()
    
    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Chat container
        chat_container = st.container()
        
        # Display chat history
        with chat_container:
            display_chat_history()
        
        # Chat input
        user_input = st.chat_input("Ask me anything about your data... 💭")
        
        if user_input:
            add_to_chat(user_input, "user")
            generate_ai_response()
            st.rerun()
    
    with col2:
        # Suggested questions
        st.markdown("### 💡 Suggested Questions")
        
        suggestions = generate_smart_suggestions(st.session_state.data)
        
        for i, suggestion in enumerate(suggestions):
            if st.button(suggestion, key=f"suggestion_{i}", use_container_width=True):
                add_to_chat(suggestion, "user")
                generate_ai_response()
                st.rerun()
        
        # Analysis shortcuts
        st.markdown("### 🚀 Quick Analysis")
        
        quick_actions = [
            ("📈 Trends Analysis", "Identify and analyze key trends in my data"),
            ("🔍 Missing Data", "Analyze missing values and suggest solutions"),
            ("📊 Statistical Summary", "Provide detailed statistical analysis"),
            ("🎯 Outlier Detection", "Find and analyze outliers in my data"),
            ("💡 Business Insights", "Generate business insights from my data"),
            ("🤖 ML Recommendations", "Suggest machine learning approaches")
        ]
        
        for emoji_action, query in quick_actions:
            if st.button(emoji_action, key=f"quick_{emoji_action}", use_container_width=True):
                add_to_chat(query, "user")
                generate_ai_response()
                st.rerun()

def display_chat_history():
    """Display chat messages with proper styling"""
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.write(message["content"])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                # Check if content has special formatting
                content = message["content"]
                
                if "```" in content:
                    # Handle code blocks
                    parts = content.split("```")
                    for i, part in enumerate(parts):
                        if i % 2 == 0:
                            # Regular text
                            if part.strip():
                                st.write(part.strip())
                        else:
                            # Code block
                            if part.startswith("python"):
                                st.code(part[6:], language="python")
                            elif part.startswith("sql"):
                                st.code(part[3:], language="sql")
                            else:
                                st.code(part)
                else:
                    st.write(content)
                
                # Add action buttons if applicable
                if "analysis" in content.lower() or "chart" in content.lower():
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        if st.button("📊 Generate Chart", key=f"chart_{len(st.session_state.chat_history)}"):
                            add_to_chat("Create a visualization for this analysis", "user")
                            generate_ai_response()
                            st.rerun()
                    with col2:
                        if st.button("📋 Export Results", key=f"export_{len(st.session_state.chat_history)}"):
                            st.success("✅ Results exported to reports!")
                    with col3:
                        if st.button("🔍 Deep Dive", key=f"dive_{len(st.session_state.chat_history)}"):
                            add_to_chat("Provide a deeper analysis of these findings", "user")
                            generate_ai_response()
                            st.rerun()

def add_to_chat(content, role):
    """Add message to chat history"""
    st.session_state.chat_history.append({
        "role": role,
        "content": content,
        "timestamp": pd.Timestamp.now()
    })

def generate_ai_response():
    """Generate AI response based on user input and data context"""
    if not st.session_state.chat_history:
        return
    
    # Get the latest user message
    latest_message = st.session_state.chat_history[-1]
    if latest_message["role"] != "user":
        return
    
    user_query = latest_message["content"]
    
    with st.spinner("🤖 Thinking..."):
        try:
            # Generate context-aware response
            response = st.session_state.ai_assistant.chat_with_data(
                user_query,
                st.session_state.data,
                st.session_state.chat_history[:-1]  # Exclude the current message
            )
            
            add_to_chat(response, "assistant")
            
        except Exception as e:
            error_response = f"❌ I encountered an error: {str(e)}\n\nLet me try to help you in a different way. Could you rephrase your question?"
            add_to_chat(error_response, "assistant")

def generate_smart_suggestions(df):
    """Generate smart question suggestions based on data characteristics"""
    suggestions = []
    
    # Analyze data characteristics
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    date_cols = [col for col in df.columns if 'date' in col.lower() or df[col].dtype == 'datetime64[ns]']
    
    # Generate contextual suggestions
    if numeric_cols:
        suggestions.append(f"What's the correlation between {numeric_cols[0]} and other variables?")
        suggestions.append(f"Show me the distribution of {numeric_cols[0]}")
    
    if categorical_cols:
        suggestions.append(f"How many unique values are in {categorical_cols[0]}?")
        suggestions.append(f"What's the breakdown by {categorical_cols[0]}?")
    
    if date_cols:
        suggestions.append(f"Show me trends over time for {date_cols[0]}")
        suggestions.append("What patterns do you see in the time series data?")
    
    # General suggestions
    general_suggestions = [
        "What are the key insights from this data?",
        "Are there any anomalies I should know about?",
        "What machine learning models would work best?",
        "How can I improve data quality?",
        "What business recommendations do you have?",
        "Find the most important variables"
    ]
    
    # Combine and limit suggestions
    all_suggestions = suggestions + general_suggestions
    return all_suggestions[:8]  # Return top 8 suggestions

def analyze_user_intent(user_query):
    """Analyze user intent to provide better responses"""
    intent_keywords = {
        'visualization': ['chart', 'plot', 'graph', 'visualize', 'show'],
        'statistics': ['mean', 'average', 'sum', 'count', 'statistics', 'summary'],
        'correlation': ['correlation', 'relationship', 'connected', 'related'],
        'missing_data': ['missing', 'null', 'empty', 'incomplete'],
        'outliers': ['outlier', 'anomaly', 'unusual', 'extreme'],
        'trends': ['trend', 'pattern', 'time', 'over time', 'temporal'],
        'ml_model': ['model', 'predict', 'machine learning', 'algorithm'],
        'business': ['insight', 'recommendation', 'business', 'actionable']
    }
    
    query_lower = user_query.lower()
    detected_intents = []
    
    for intent, keywords in intent_keywords.items():
        if any(keyword in query_lower for keyword in keywords):
            detected_intents.append(intent)
    
    return detected_intents if detected_intents else ['general']

# Chat export functionality
def export_chat_history():
    """Export chat history to different formats"""
    if not st.session_state.chat_history:
        st.warning("No chat history to export")
        return
    
    # Convert to exportable format
    export_data = []
    for msg in st.session_state.chat_history:
        export_data.append({
            'timestamp': msg['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
            'role': msg['role'],
            'content': msg['content']
        })
    
    # Create downloadable content
    chat_df = pd.DataFrame(export_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV export
        csv = chat_df.to_csv(index=False)
        st.download_button(
            label="📄 Download as CSV",
            data=csv,
            file_name="chat_history.csv",
            mime="text/csv"
        )
    
    with col2:
        # JSON export
        json_str = json.dumps(export_data, indent=2)
        st.download_button(
            label="📋 Download as JSON",
            data=json_str,
            file_name="chat_history.json",
            mime="application/json"
        )

if __name__ == "__main__":
    main()
