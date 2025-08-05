import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.visualization import VisualizationEngine
from utils.data_processor import DataProcessor
import seaborn as sns

st.set_page_config(page_title="📈 Analytics", page_icon="📈", layout="wide")

def main():
    st.title("📈 Advanced Analytics Dashboard")
    st.markdown("### Interactive data exploration and visualization 🎯")
    
    # Initialize components
    if 'viz_engine' not in st.session_state:
        st.session_state.viz_engine = VisualizationEngine()
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
    
    # Check if data is available
    if st.session_state.data is None:
        st.warning("📤 No data loaded. Please upload data first from the Data Upload page.")
        return
    
    df = st.session_state.data
    
    # Analytics modes
    analysis_mode = st.radio(
        "Choose Analysis Mode:",
        ["🔍 Exploratory Analysis", "📊 Custom Dashboard", "🎯 Smart Insights", "📈 Comparative Analysis"],
        horizontal=True
    )
    
    if analysis_mode == "🔍 Exploratory Analysis":
        exploratory_analysis(df)
    elif analysis_mode == "📊 Custom Dashboard":
        custom_dashboard(df)
    elif analysis_mode == "🎯 Smart Insights":
        smart_insights(df)
    else:
        comparative_analysis(df)

def exploratory_analysis(df):
    st.markdown("## 🔍 Exploratory Data Analysis")
    
    # Data overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Records", f"{len(df):,}")
    with col2:
        st.metric("📋 Features", len(df.columns))
    with col3:
        st.metric("❓ Missing Values", df.isnull().sum().sum())
    with col4:
        memory_mb = df.memory_usage(deep=True).sum() / 1024**2
        st.metric("💾 Memory Usage", f"{memory_mb:.1f} MB")
    
    # Column analysis tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Univariate", "🔗 Bivariate", "📈 Distributions", "🌡️ Correlations"])
    
    with tab1:
        univariate_analysis(df)
    
    with tab2:
        bivariate_analysis(df)
    
    with tab3:
        distribution_analysis(df)
    
    with tab4:
        correlation_analysis(df)

def univariate_analysis(df):
    st.markdown("### 📊 Univariate Analysis")
    
    # Column selection
    column = st.selectbox("Select column to analyze", df.columns)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Basic statistics
        st.markdown("#### 📈 Basic Statistics")
        
        if df[column].dtype in ['object', 'category']:
            # Categorical analysis
            value_counts = df[column].value_counts().head(10)
            st.dataframe(value_counts.reset_index())
            
            # Pie chart
            fig = px.pie(
                values=value_counts.values,
                names=value_counts.index,
                title=f"Distribution of {column}"
            )
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            # Numerical analysis
            stats = df[column].describe()
            st.dataframe(stats.round(2))
            
            # Box plot
            fig = px.box(df, y=column, title=f"Box Plot of {column}")
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if df[column].dtype not in ['object', 'category']:
            # Histogram
            st.markdown("#### 📊 Distribution")
            
            fig = px.histogram(
                df, 
                x=column, 
                nbins=30,
                title=f"Histogram of {column}",
                marginal="box"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Outlier detection
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[column] < Q1 - 1.5*IQR) | (df[column] > Q3 + 1.5*IQR)]
            
            if len(outliers) > 0:
                st.warning(f"⚠️ Found {len(outliers)} potential outliers")
                if st.checkbox("Show outliers"):
                    st.dataframe(outliers)
        else:
            # Bar chart for categorical
            st.markdown("#### 📊 Value Counts")
            
            value_counts = df[column].value_counts().head(10)
            fig = px.bar(
                x=value_counts.index,
                y=value_counts.values,
                title=f"Top 10 Values in {column}"
            )
            fig.update_xaxes(title=column)
            fig.update_yaxes(title="Count")
            st.plotly_chart(fig, use_container_width=True)

def bivariate_analysis(df):
    st.markdown("### 🔗 Bivariate Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_column = st.selectbox("Select X variable", df.columns, key="x_var")
    with col2:
        y_column = st.selectbox("Select Y variable", df.columns, key="y_var")
    
    if x_column != y_column:
        # Determine chart type based on data types
        x_is_numeric = df[x_column].dtype in ['int64', 'float64']
        y_is_numeric = df[y_column].dtype in ['int64', 'float64']
        
        if x_is_numeric and y_is_numeric:
            # Scatter plot
            fig = px.scatter(
                df, 
                x=x_column, 
                y=y_column,
                title=f"{y_column} vs {x_column}",
                trendline="ols"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Correlation
            correlation = df[x_column].corr(df[y_column])
            st.metric("📊 Correlation Coefficient", f"{correlation:.3f}")
            
        elif x_is_numeric and not y_is_numeric:
            # Box plot
            fig = px.box(
                df, 
                x=y_column, 
                y=x_column,
                title=f"{x_column} by {y_column}"
            )
            st.plotly_chart(fig, use_container_width=True)
            
        elif not x_is_numeric and y_is_numeric:
            # Box plot
            fig = px.box(
                df, 
                x=x_column, 
                y=y_column,
                title=f"{y_column} by {x_column}"
            )
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            # Cross-tabulation
            crosstab = pd.crosstab(df[x_column], df[y_column])
            st.dataframe(crosstab)
            
            # Heatmap
            fig = px.imshow(
                crosstab.values,
                x=crosstab.columns,
                y=crosstab.index,
                title=f"Cross-tabulation: {x_column} vs {y_column}",
                aspect="auto"
            )
            st.plotly_chart(fig, use_container_width=True)

def distribution_analysis(df):
    st.markdown("### 📈 Distribution Analysis")
    
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) == 0:
        st.warning("No numeric columns found for distribution analysis")
        return
    
    # Multiple distribution comparison
    selected_columns = st.multiselect(
        "Select columns for distribution comparison",
        numeric_columns,
        default=numeric_columns[:3] if len(numeric_columns) >= 3 else numeric_columns
    )
    
    if selected_columns:
        # Distribution plots
        fig = make_subplots(
            rows=len(selected_columns), 
            cols=2,
            subplot_titles=[f"{col} - Histogram" for col in selected_columns] + 
                          [f"{col} - Box Plot" for col in selected_columns],
            specs=[[{"secondary_y": False}, {"secondary_y": False}] for _ in selected_columns]
        )
        
        for i, col in enumerate(selected_columns):
            # Histogram
            fig.add_trace(
                go.Histogram(x=df[col], name=f"{col} Histogram", showlegend=False),
                row=i+1, col=1
            )
            
            # Box plot
            fig.add_trace(
                go.Box(y=df[col], name=f"{col} Box", showlegend=False),
                row=i+1, col=2
            )
        
        fig.update_layout(height=300*len(selected_columns), title_text="Distribution Analysis")
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistical summary
        st.markdown("#### 📊 Statistical Summary")
        summary_stats = df[selected_columns].describe().round(3)
        st.dataframe(summary_stats, use_container_width=True)
        
        # Normality tests
        st.markdown("#### 🔬 Distribution Properties")
        
        properties_data = []
        for col in selected_columns:
            skewness = df[col].skew()
            kurtosis = df[col].kurtosis()
            
            # Interpretation
            skew_interpretation = "Right-skewed" if skewness > 0.5 else "Left-skewed" if skewness < -0.5 else "Approximately symmetric"
            kurt_interpretation = "Heavy-tailed" if kurtosis > 0 else "Light-tailed"
            
            properties_data.append({
                'Column': col,
                'Skewness': round(skewness, 3),
                'Skew_Type': skew_interpretation,
                'Kurtosis': round(kurtosis, 3),
                'Kurt_Type': kurt_interpretation
            })
        
        properties_df = pd.DataFrame(properties_data)
        st.dataframe(properties_df, use_container_width=True)

def correlation_analysis(df):
    st.markdown("### 🌡️ Correlation Analysis")
    
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis")
        return
    
    # Correlation matrix
    correlation_matrix = df[numeric_columns].corr()
    
    # Correlation heatmap
    fig = px.imshow(
        correlation_matrix,
        title="Correlation Matrix Heatmap",
        color_continuous_scale="RdBu",
        aspect="auto"
    )
    
    # Add correlation values as text
    fig.update_traces(
        text=correlation_matrix.round(2).values,
        texttemplate="%{text}",
        textfont={"size": 10}
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Strong correlations
    st.markdown("#### 🔥 Strong Correlations")
    
    # Find strong correlations (> 0.7 or < -0.7)
    strong_corr = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_value = correlation_matrix.iloc[i, j]
            if abs(corr_value) > 0.7:
                strong_corr.append({
                    'Variable 1': correlation_matrix.columns[i],
                    'Variable 2': correlation_matrix.columns[j],
                    'Correlation': round(corr_value, 3),
                    'Strength': 'Very Strong' if abs(corr_value) > 0.9 else 'Strong'
                })
    
    if strong_corr:
        strong_corr_df = pd.DataFrame(strong_corr)
        st.dataframe(strong_corr_df, use_container_width=True)
    else:
        st.info("No strong correlations (|r| > 0.7) found")
    
    # Correlation insights
    if len(strong_corr) > 0:
        st.markdown("#### 💡 Correlation Insights")
        for corr in strong_corr[:3]:  # Show top 3
            if corr['Correlation'] > 0:
                st.success(f"✅ **{corr['Variable 1']}** and **{corr['Variable 2']}** are positively correlated (r={corr['Correlation']})")
            else:
                st.error(f"❌ **{corr['Variable 1']}** and **{corr['Variable 2']}** are negatively correlated (r={corr['Correlation']})")

def custom_dashboard(df):
    st.markdown("## 📊 Custom Dashboard Builder")
    
    # Dashboard layout selection
    layout = st.selectbox(
        "Choose dashboard layout",
        ["2x2 Grid", "1x3 Row", "3x1 Column", "Mixed Layout"]
    )
    
    # Chart type selection
    available_charts = {
        "📊 Bar Chart": "bar",
        "📈 Line Chart": "line",
        "🍰 Pie Chart": "pie",
        "🎯 Scatter Plot": "scatter",
        "📦 Box Plot": "box",
        "🌡️ Heatmap": "heatmap"
    }
    
    if layout == "2x2 Grid":
        create_2x2_dashboard(df, available_charts)
    elif layout == "1x3 Row":
        create_1x3_dashboard(df, available_charts)
    elif layout == "3x1 Column":
        create_3x1_dashboard(df, available_charts)
    else:
        create_mixed_dashboard(df, available_charts)

def create_2x2_dashboard(df, available_charts):
    """Create a 2x2 grid dashboard"""
    col1, col2 = st.columns(2)
    
    # Top row
    with col1:
        st.markdown("### 📊 Chart 1")
        chart1_type = st.selectbox("Chart type", list(available_charts.keys()), key="chart1")
        chart1_config = configure_chart(df, available_charts[chart1_type], "chart1")
        if chart1_config:
            fig1 = create_chart(df, chart1_config)
            st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Chart 2")
        chart2_type = st.selectbox("Chart type", list(available_charts.keys()), key="chart2")
        chart2_config = configure_chart(df, available_charts[chart2_type], "chart2")
        if chart2_config:
            fig2 = create_chart(df, chart2_config)
            st.plotly_chart(fig2, use_container_width=True)
    
    # Bottom row
    with col1:
        st.markdown("### 📊 Chart 3")
        chart3_type = st.selectbox("Chart type", list(available_charts.keys()), key="chart3")
        chart3_config = configure_chart(df, available_charts[chart3_type], "chart3")
        if chart3_config:
            fig3 = create_chart(df, chart3_config)
            st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Chart 4")
        chart4_type = st.selectbox("Chart type", list(available_charts.keys()), key="chart4")
        chart4_config = configure_chart(df, available_charts[chart4_type], "chart4")
        if chart4_config:
            fig4 = create_chart(df, chart4_config)
            st.plotly_chart(fig4, use_container_width=True)

def create_1x3_dashboard(df, available_charts):
    """Create a 1x3 row dashboard"""
    col1, col2, col3 = st.columns(3)
    
    charts = [col1, col2, col3]
    for i, col in enumerate(charts):
        with col:
            st.markdown(f"### 📊 Chart {i+1}")
            chart_type = st.selectbox("Chart type", list(available_charts.keys()), key=f"chart_row_{i}")
            chart_config = configure_chart(df, available_charts[chart_type], f"chart_row_{i}")
            if chart_config:
                fig = create_chart(df, chart_config)
                st.plotly_chart(fig, use_container_width=True)

def create_3x1_dashboard(df, available_charts):
    """Create a 3x1 column dashboard"""
    for i in range(3):
        st.markdown(f"### 📊 Chart {i+1}")
        col1, col2 = st.columns([1, 3])
        
        with col1:
            chart_type = st.selectbox("Chart type", list(available_charts.keys()), key=f"chart_col_{i}")
            chart_config = configure_chart(df, available_charts[chart_type], f"chart_col_{i}")
        
        with col2:
            if chart_config:
                fig = create_chart(df, chart_config)
                st.plotly_chart(fig, use_container_width=True)

def create_mixed_dashboard(df, available_charts):
    """Create a mixed layout dashboard"""
    # Large chart on top
    st.markdown("### 📊 Main Chart")
    main_chart_type = st.selectbox("Main chart type", list(available_charts.keys()), key="main_chart")
    main_chart_config = configure_chart(df, available_charts[main_chart_type], "main_chart")
    if main_chart_config:
        fig_main = create_chart(df, main_chart_config)
        st.plotly_chart(fig_main, use_container_width=True)
    
    # Two smaller charts below
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Supporting Chart 1")
        support1_type = st.selectbox("Chart type", list(available_charts.keys()), key="support1")
        support1_config = configure_chart(df, available_charts[support1_type], "support1")
        if support1_config:
            fig_support1 = create_chart(df, support1_config)
            st.plotly_chart(fig_support1, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Supporting Chart 2")
        support2_type = st.selectbox("Chart type", list(available_charts.keys()), key="support2")
        support2_config = configure_chart(df, available_charts[support2_type], "support2")
        if support2_config:
            fig_support2 = create_chart(df, support2_config)
            st.plotly_chart(fig_support2, use_container_width=True)

def configure_chart(df, chart_type, key_prefix):
    """Configure chart parameters based on chart type"""
    config = {"type": chart_type}
    
    if chart_type in ["bar", "line", "scatter"]:
        config["x"] = st.selectbox("X-axis", df.columns, key=f"{key_prefix}_x")
        config["y"] = st.selectbox("Y-axis", df.select_dtypes(include=[np.number]).columns, key=f"{key_prefix}_y")
        
        if chart_type == "scatter":
            config["color"] = st.selectbox("Color by", [None] + df.columns.tolist(), key=f"{key_prefix}_color")
    
    elif chart_type == "pie":
        config["values"] = st.selectbox("Values", df.select_dtypes(include=[np.number]).columns, key=f"{key_prefix}_values")
        config["names"] = st.selectbox("Names", df.columns, key=f"{key_prefix}_names")
    
    elif chart_type == "box":
        config["y"] = st.selectbox("Y-axis", df.select_dtypes(include=[np.number]).columns, key=f"{key_prefix}_y")
        config["x"] = st.selectbox("Group by", [None] + df.columns.tolist(), key=f"{key_prefix}_x")
    
    elif chart_type == "heatmap":
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 2:
            config["data"] = "correlation"
        else:
            st.warning("Heatmap requires at least 2 numeric columns")
            return None
    
    config["title"] = st.text_input("Chart title", f"Chart Analysis", key=f"{key_prefix}_title")
    
    return config

def create_chart(df, config):
    """Create chart based on configuration"""
    chart_type = config["type"]
    
    if chart_type == "bar":
        fig = px.bar(df, x=config["x"], y=config["y"], title=config["title"])
    
    elif chart_type == "line":
        fig = px.line(df, x=config["x"], y=config["y"], title=config["title"])
    
    elif chart_type == "scatter":
        fig = px.scatter(
            df, 
            x=config["x"], 
            y=config["y"], 
            color=config.get("color"),
            title=config["title"]
        )
    
    elif chart_type == "pie":
        fig = px.pie(
            df, 
            values=config["values"], 
            names=config["names"], 
            title=config["title"]
        )
    
    elif chart_type == "box":
        fig = px.box(
            df, 
            y=config["y"], 
            x=config.get("x"),
            title=config["title"]
        )
    
    elif chart_type == "heatmap":
        corr_matrix = df.select_dtypes(include=[np.number]).corr()
        fig = px.imshow(
            corr_matrix,
            title=config["title"],
            color_continuous_scale="RdBu"
        )
    
    return fig

def smart_insights(df):
    st.markdown("## 🎯 AI-Powered Smart Insights")
    
    if st.button("🚀 Generate Comprehensive Analysis"):
        with st.spinner("🤖 AI is analyzing your data..."):
            # Generate multiple insights
            insights = generate_smart_insights(df)
            
            # Display insights in organized sections
            for section, section_insights in insights.items():
                st.markdown(f"### {section}")
                for insight in section_insights:
                    st.write(f"• {insight}")
                st.markdown("---")

def generate_smart_insights(df):
    """Generate AI-powered insights about the data"""
    insights = {
        "📊 Data Quality Insights": [],
        "📈 Statistical Insights": [],
        "🔍 Pattern Recognition": [],
        "💡 Business Recommendations": []
    }
    
    # Data quality insights
    null_percentage = (df.isnull().sum() / len(df) * 100).round(2)
    high_null_cols = null_percentage[null_percentage > 20].index.tolist()
    
    if high_null_cols:
        insights["📊 Data Quality Insights"].append(
            f"Columns with high missing values (>20%): {', '.join(high_null_cols)}"
        )
    
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        insights["📊 Data Quality Insights"].append(
            f"Found {duplicates} duplicate records ({duplicates/len(df)*100:.1f}% of data)"
        )
    
    # Statistical insights
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols[:3]:  # Top 3 numeric columns
        skewness = df[col].skew()
        if abs(skewness) > 1:
            skew_direction = "right" if skewness > 0 else "left"
            insights["📈 Statistical Insights"].append(
                f"{col} is highly {skew_direction}-skewed (skewness: {skewness:.2f})"
            )
    
    # Pattern recognition
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols[:2]:  # Top 2 categorical columns
        value_counts = df[col].value_counts()
        dominant_value = value_counts.index[0]
        dominant_percentage = value_counts.iloc[0] / len(df) * 100
        
        if dominant_percentage > 50:
            insights["🔍 Pattern Recognition"].append(
                f"{col}: '{dominant_value}' dominates with {dominant_percentage:.1f}% of records"
            )
    
    # Business recommendations
    insights["💡 Business Recommendations"].extend([
        "Consider data cleaning for high missing value columns",
        "Investigate outliers in skewed numerical columns",
        "Explore relationships between highly correlated variables",
        "Segment analysis based on dominant categorical patterns"
    ])
    
    return insights

def comparative_analysis(df):
    st.markdown("## 📈 Comparative Analysis")
    st.info("Compare different segments, time periods, or groups in your data")
    
    # Select comparison dimension
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    date_cols = [col for col in df.columns if 'date' in col.lower()]
    
    comparison_type = st.radio(
        "Comparison Type:",
        ["📊 Categorical Comparison", "📅 Time-based Comparison", "🎯 Custom Segments"],
        horizontal=True
    )
    
    if comparison_type == "📊 Categorical Comparison" and categorical_cols:
        categorical_comparison(df, categorical_cols)
    elif comparison_type == "📅 Time-based Comparison" and date_cols:
        time_based_comparison(df, date_cols)
    else:
        custom_segment_comparison(df)

def categorical_comparison(df, categorical_cols):
    """Compare different categories"""
    groupby_col = st.selectbox("Group by", categorical_cols)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        metric_col = st.selectbox("Compare metric", numeric_cols)
        
        # Summary statistics by group
        grouped_stats = df.groupby(groupby_col)[metric_col].agg(['count', 'mean', 'median', 'std']).round(2)
        
        st.markdown("### 📊 Group Statistics")
        st.dataframe(grouped_stats, use_container_width=True)
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart of means
            fig = px.bar(
                x=grouped_stats.index,
                y=grouped_stats['mean'],
                title=f"Average {metric_col} by {groupby_col}"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Box plot
            fig = px.box(
                df,
                x=groupby_col,
                y=metric_col,
                title=f"Distribution of {metric_col} by {groupby_col}"
            )
            st.plotly_chart(fig, use_container_width=True)

def time_based_comparison(df, date_cols):
    """Compare across time periods"""
    date_col = st.selectbox("Select date column", date_cols)
    
    # Convert to datetime if needed
    if df[date_col].dtype == 'object':
        df[date_col] = pd.to_datetime(df[date_col])
    
    # Time grouping options
    time_group = st.selectbox(
        "Group by time period",
        ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"]
    )
    
    # Create time groups
    if time_group == "Daily":
        df['time_group'] = df[date_col].dt.date
    elif time_group == "Weekly":
        df['time_group'] = df[date_col].dt.to_period('W')
    elif time_group == "Monthly":
        df['time_group'] = df[date_col].dt.to_period('M')
    elif time_group == "Quarterly":
        df['time_group'] = df[date_col].dt.to_period('Q')
    else:  # Yearly
        df['time_group'] = df[date_col].dt.year
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        metric_col = st.selectbox("Select metric to analyze", numeric_cols)
        
        # Time series analysis
        time_series = df.groupby('time_group')[metric_col].agg(['count', 'sum', 'mean']).reset_index()
        
        # Line chart
        fig = px.line(
            time_series,
            x='time_group',
            y='mean',
            title=f"{metric_col} Trend Over Time ({time_group})"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Growth analysis
        time_series['growth_rate'] = time_series['mean'].pct_change() * 100
        
        st.markdown("### 📈 Growth Analysis")
        st.dataframe(time_series.round(2), use_container_width=True)

def custom_segment_comparison(df):
    """Create custom segments for comparison"""
    st.markdown("### 🎯 Custom Segment Analysis")
    st.info("Create custom segments based on your business logic")
    
    # Allow users to create custom segments
    segment_rules = []
    
    with st.expander("➕ Add Segment Rule"):
        col = st.selectbox("Column", df.columns)
        
        if df[col].dtype in ['object', 'category']:
            operator = st.selectbox("Operator", ["equals", "contains"])
            value = st.text_input("Value")
        else:
            operator = st.selectbox("Operator", ["greater than", "less than", "equals", "between"])
            if operator == "between":
                value1 = st.number_input("Min value")
                value2 = st.number_input("Max value")
                value = f"{value1}-{value2}"
            else:
                value = st.number_input("Value")
        
        segment_name = st.text_input("Segment name")
        
        if st.button("Add Rule"):
            segment_rules.append({
                'column': col,
                'operator': operator,
                'value': value,
                'name': segment_name
            })
    
    if segment_rules:
        st.write("Current segments:", segment_rules)
        # Implementation of segment application would go here

if __name__ == "__main__":
    main()
