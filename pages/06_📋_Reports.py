import streamlit as st
import pandas as pd
import numpy as np
from utils.report_generator import ReportGenerator
from utils.data_processor import DataProcessor
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io

st.set_page_config(page_title="📋 Reports", page_icon="📋", layout="wide")

def main():
    st.title("📋 Professional Reports & Exports")
    st.markdown("### Generate comprehensive reports and dashboards 📊✨")
    
    # Initialize components
    if 'report_generator' not in st.session_state:
        st.session_state.report_generator = ReportGenerator()
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
    
    # Check if data is available
    if st.session_state.data is None:
        st.warning("📤 No data loaded. Please upload data first from the Data Upload page.")
        return
    
    df = st.session_state.data
    
    # Report type selection
    report_type = st.radio(
        "Choose Report Type:",
        ["📊 Executive Summary", "📈 Detailed Analytics", "🤖 AI Insights Report", "📋 Custom Report", "💼 Business Dashboard"],
        horizontal=True
    )
    
    if report_type == "📊 Executive Summary":
        generate_executive_summary(df)
    elif report_type == "📈 Detailed Analytics":
        generate_detailed_analytics(df)
    elif report_type == "🤖 AI Insights Report":
        generate_ai_insights_report(df)
    elif report_type == "📋 Custom Report":
        generate_custom_report(df)
    else:
        generate_business_dashboard(df)

def generate_executive_summary(df):
    st.markdown("## 📊 Executive Summary Report")
    st.info("Generate a high-level overview perfect for stakeholders and executives")
    
    # Report configuration
    col1, col2 = st.columns(2)
    
    with col1:
        company_name = st.text_input("Company/Project Name", "Data Analysis Project")
        report_title = st.text_input("Report Title", "Executive Data Summary")
        author_name = st.text_input("Author Name", "Data Science Team")
    
    with col2:
        report_period = st.text_input("Reporting Period", f"Generated on {datetime.now().strftime('%B %Y')}")
        include_charts = st.checkbox("Include visualizations", value=True)
        include_recommendations = st.checkbox("Include AI recommendations", value=True)
    
    # Key metrics selection
    st.markdown("### 🎯 Key Metrics to Highlight")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if numeric_cols:
        key_metrics = st.multiselect(
            "Select key metrics for executive summary",
            numeric_cols,
            default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
        )
    else:
        key_metrics = []
        st.warning("No numeric columns found for key metrics")
    
    if st.button("📋 Generate Executive Summary", type="primary"):
        with st.spinner("🔄 Generating executive summary..."):
            try:
                # Generate executive summary content
                summary_data = {
                    'company_name': company_name,
                    'report_title': report_title,
                    'author_name': author_name,
                    'report_period': report_period,
                    'data_overview': get_data_overview(df),
                    'key_metrics': get_key_metrics_summary(df, key_metrics),
                    'insights': get_executive_insights(df),
                    'recommendations': get_executive_recommendations(df) if include_recommendations else []
                }
                
                # Display preview
                display_executive_summary_preview(summary_data, df, include_charts)
                
                # Generate downloadable reports
                generate_downloadable_reports(summary_data, df, "executive_summary")
                
            except Exception as e:
                st.error(f"❌ Error generating summary: {str(e)}")

def generate_detailed_analytics(df):
    st.markdown("## 📈 Detailed Analytics Report")
    st.info("Comprehensive analysis with detailed statistics and visualizations")
    
    # Analysis sections to include
    st.markdown("### 📋 Report Sections")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sections = {
            "data_overview": st.checkbox("📊 Data Overview", value=True),
            "descriptive_stats": st.checkbox("📈 Descriptive Statistics", value=True),
            "correlation_analysis": st.checkbox("🔗 Correlation Analysis", value=True),
            "distribution_analysis": st.checkbox("📊 Distribution Analysis", value=True)
        }
    
    with col2:
        sections.update({
            "outlier_analysis": st.checkbox("🎯 Outlier Detection", value=True),
            "missing_data": st.checkbox("❓ Missing Data Analysis", value=True),
            "trend_analysis": st.checkbox("📈 Trend Analysis", value=True),
            "segment_analysis": st.checkbox("🎭 Segment Analysis", value=True)
        })
    
    # Advanced options
    with st.expander("⚙️ Advanced Options"):
        include_code = st.checkbox("Include analysis code snippets")
        include_methodology = st.checkbox("Include methodology section", value=True)
        chart_style = st.selectbox("Chart style", ["Professional", "Modern", "Classic"])
    
    if st.button("📈 Generate Detailed Report", type="primary"):
        with st.spinner("🔄 Generating detailed analytics report..."):
            try:
                # Generate comprehensive analysis
                detailed_analysis = perform_detailed_analysis(df, sections)
                
                # Display sections
                display_detailed_analysis(detailed_analysis, df)
                
                # Generate downloadable version
                report_data = {
                    'title': 'Detailed Analytics Report',
                    'sections': sections,
                    'analysis': detailed_analysis,
                    'methodology': include_methodology,
                    'code_snippets': include_code
                }
                
                generate_downloadable_reports(report_data, df, "detailed_analytics")
                
            except Exception as e:
                st.error(f"❌ Error generating detailed report: {str(e)}")

def generate_ai_insights_report(df):
    st.markdown("## 🤖 AI-Powered Insights Report")
    st.info("Let AI analyze your data and generate intelligent insights and recommendations")
    
    # AI analysis options
    col1, col2 = st.columns(2)
    
    with col1:
        analysis_depth = st.selectbox(
            "Analysis Depth",
            ["📊 Standard Analysis", "🔍 Deep Dive", "🚀 Comprehensive Audit"]
        )
        
        focus_areas = st.multiselect(
            "Focus Areas",
            ["🎯 Business Insights", "📈 Performance Metrics", "🔍 Anomaly Detection", "💡 Opportunities", "⚠️ Risk Factors"],
            default=["🎯 Business Insights", "📈 Performance Metrics"]
        )
    
    with col2:
        industry_context = st.selectbox(
            "Industry Context",
            ["General", "E-commerce", "Finance", "Healthcare", "Manufacturing", "Technology", "Retail"]
        )
        
        output_format = st.selectbox(
            "Report Format",
            ["📄 Executive Summary", "📊 Technical Report", "💼 Business Presentation"]
        )
    
    if st.button("🤖 Generate AI Insights", type="primary"):
        with st.spinner("🧠 AI is analyzing your data..."):
            try:
                if 'ai_assistant' not in st.session_state:
                    st.error("❌ AI Assistant not available. Please ensure OpenAI API key is configured.")
                    return
                
                # Generate AI insights
                ai_insights = st.session_state.ai_assistant.generate_comprehensive_insights(
                    df, analysis_depth, focus_areas, industry_context
                )
                
                # Display AI insights
                display_ai_insights(ai_insights)
                
                # Generate report
                report_data = {
                    'title': 'AI-Powered Insights Report',
                    'analysis_depth': analysis_depth,
                    'focus_areas': focus_areas,
                    'industry_context': industry_context,
                    'insights': ai_insights
                }
                
                generate_downloadable_reports(report_data, df, "ai_insights")
                
            except Exception as e:
                st.error(f"❌ Error generating AI insights: {str(e)}")

def generate_custom_report(df):
    st.markdown("## 📋 Custom Report Builder")
    st.info("Build a custom report with your selected components and layout")
    
    # Custom report components
    st.markdown("### 🧩 Report Components")
    
    # Available components
    available_components = {
        "📊 Data Summary": "Basic dataset overview and statistics",
        "📈 Charts & Visualizations": "Custom charts and graphs",
        "📋 Statistical Tables": "Detailed statistical breakdowns",
        "🎯 Key Performance Indicators": "Important metrics and KPIs",
        "🔍 Data Quality Assessment": "Missing values, outliers, data quality",
        "🧠 Pattern Recognition": "Identified patterns and relationships",
        "💡 Insights & Findings": "Key discoveries and insights",
        "📊 Comparative Analysis": "Segment or time-based comparisons",
        "🎭 Customer/Segment Profiles": "Detailed segment analysis",
        "📈 Trend Analysis": "Time-based trends and forecasting"
    }
    
    selected_components = []
    
    # Component selection with descriptions
    for component, description in available_components.items():
        if st.checkbox(f"{component}", help=description):
            selected_components.append(component)
    
    # Report layout and styling
    with st.expander("🎨 Report Styling & Layout"):
        col1, col2 = st.columns(2)
        
        with col1:
            report_template = st.selectbox(
                "Report Template",
                ["📄 Standard Business", "📊 Data-Focused", "💼 Executive Style", "🎨 Modern Design"]
            )
            
            color_scheme = st.selectbox(
                "Color Scheme",
                ["🔵 Professional Blue", "🟢 Business Green", "🟣 Modern Purple", "⚫ Classic Monochrome"]
            )
        
        with col2:
            include_toc = st.checkbox("Include Table of Contents", value=True)
            include_appendix = st.checkbox("Include Data Appendix")
            page_numbers = st.checkbox("Add page numbers", value=True)
    
    # Custom sections
    with st.expander("➕ Add Custom Sections"):
        custom_sections = []
        
        for i in range(3):
            section_title = st.text_input(f"Custom Section {i+1} Title", key=f"custom_title_{i}")
            section_content = st.text_area(f"Section {i+1} Content", key=f"custom_content_{i}")
            
            if section_title and section_content:
                custom_sections.append({
                    'title': section_title,
                    'content': section_content
                })
    
    if selected_components and st.button("📋 Generate Custom Report", type="primary"):
        with st.spinner("🔄 Building your custom report..."):
            try:
                # Generate custom report
                custom_report_data = build_custom_report(
                    df, selected_components, custom_sections, 
                    report_template, color_scheme
                )
                
                # Display preview
                display_custom_report_preview(custom_report_data, df)
                
                # Generate downloads
                generate_downloadable_reports(custom_report_data, df, "custom_report")
                
            except Exception as e:
                st.error(f"❌ Error generating custom report: {str(e)}")

def generate_business_dashboard(df):
    st.markdown("## 💼 Business Dashboard Export")
    st.info("Create interactive dashboards for business stakeholders")
    
    # Dashboard configuration
    col1, col2 = st.columns(2)
    
    with col1:
        dashboard_type = st.selectbox(
            "Dashboard Type",
            ["📊 Executive Dashboard", "📈 Performance Dashboard", "🎯 KPI Dashboard", "📋 Operational Dashboard"]
        )
        
        update_frequency = st.selectbox(
            "Update Frequency",
            ["📅 Daily", "📅 Weekly", "📅 Monthly", "📅 Quarterly", "🔄 Real-time"]
        )
    
    with col2:
        target_audience = st.selectbox(
            "Target Audience",
            ["👔 Executives", "📊 Analysts", "💼 Managers", "👥 Operations Team", "🎯 All Stakeholders"]
        )
        
        export_format = st.multiselect(
            "Export Formats",
            ["📊 Interactive HTML", "📋 Excel Dashboard", "📄 PDF Report", "💼 PowerPoint"],
            default=["📊 Interactive HTML", "📋 Excel Dashboard"]
        )
    
    # Key metrics for dashboard
    st.markdown("### 🎯 Dashboard Metrics")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Primary KPIs
    primary_kpis = st.multiselect(
        "Primary KPIs (up to 4)",
        numeric_cols,
        default=numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols
    )
    
    # Secondary metrics
    secondary_metrics = st.multiselect(
        "Secondary Metrics",
        numeric_cols,
        default=[]
    )
    
    # Breakdown dimensions
    if categorical_cols:
        breakdown_dimensions = st.multiselect(
            "Breakdown Dimensions",
            categorical_cols,
            default=categorical_cols[:2] if len(categorical_cols) >= 2 else categorical_cols
        )
    else:
        breakdown_dimensions = []
    
    if st.button("💼 Generate Business Dashboard", type="primary"):
        with st.spinner("🔄 Creating business dashboard..."):
            try:
                # Generate dashboard
                dashboard_data = create_business_dashboard(
                    df, dashboard_type, primary_kpis, secondary_metrics, 
                    breakdown_dimensions, target_audience
                )
                
                # Display dashboard preview
                display_dashboard_preview(dashboard_data, df)
                
                # Generate exports
                for format_type in export_format:
                    generate_dashboard_export(dashboard_data, df, format_type)
                
            except Exception as e:
                st.error(f"❌ Error generating dashboard: {str(e)}")

# Helper functions

def get_data_overview(df):
    """Generate basic data overview"""
    return {
        'total_records': len(df),
        'total_features': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'data_types': df.dtypes.value_counts().to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2
    }

def get_key_metrics_summary(df, key_metrics):
    """Generate summary of key metrics"""
    summary = {}
    for metric in key_metrics:
        if metric in df.columns and df[metric].dtype in ['int64', 'float64']:
            summary[metric] = {
                'total': df[metric].sum(),
                'average': df[metric].mean(),
                'median': df[metric].median(),
                'min': df[metric].min(),
                'max': df[metric].max(),
                'std': df[metric].std()
            }
    return summary

def get_executive_insights(df):
    """Generate high-level insights for executives"""
    insights = []
    
    # Data scale insight
    insights.append(f"Dataset contains {len(df):,} records across {len(df.columns)} variables")
    
    # Missing data insight
    missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
    if missing_pct > 5:
        insights.append(f"Data completeness: {100-missing_pct:.1f}% (consider data quality improvements)")
    else:
        insights.append(f"High data quality with {100-missing_pct:.1f}% completeness")
    
    # Numeric insights
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        total_value = df[numeric_cols].sum().sum()
        insights.append(f"Total quantitative value across all metrics: {total_value:,.0f}")
    
    return insights

def get_executive_recommendations(df):
    """Generate executive-level recommendations"""
    recommendations = []
    
    # Data quality recommendations
    missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
    if missing_pct > 10:
        recommendations.append("📋 Implement data quality improvement processes")
    
    # Scale recommendations
    if len(df) < 1000:
        recommendations.append("📈 Consider expanding data collection for more robust insights")
    elif len(df) > 100000:
        recommendations.append("🚀 Leverage big data analytics tools for enhanced performance")
    
    # Analysis recommendations
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 5:
        recommendations.append("📊 Implement automated monitoring dashboards for key metrics")
    
    recommendations.append("🤖 Consider implementing predictive analytics for strategic planning")
    recommendations.append("📈 Establish regular reporting cycles for data-driven decision making")
    
    return recommendations

def perform_detailed_analysis(df, sections):
    """Perform comprehensive detailed analysis"""
    analysis = {}
    
    if sections.get("data_overview"):
        analysis["data_overview"] = get_detailed_data_overview(df)
    
    if sections.get("descriptive_stats"):
        analysis["descriptive_stats"] = get_descriptive_statistics(df)
    
    if sections.get("correlation_analysis"):
        analysis["correlation_analysis"] = get_correlation_analysis(df)
    
    if sections.get("distribution_analysis"):
        analysis["distribution_analysis"] = get_distribution_analysis(df)
    
    if sections.get("outlier_analysis"):
        analysis["outlier_analysis"] = get_outlier_analysis(df)
    
    if sections.get("missing_data"):
        analysis["missing_data"] = get_missing_data_analysis(df)
    
    return analysis

def get_detailed_data_overview(df):
    """Detailed data overview with comprehensive statistics"""
    overview = {
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'memory_usage': df.memory_usage(deep=True).to_dict(),
        'null_counts': df.isnull().sum().to_dict(),
        'unique_counts': df.nunique().to_dict()
    }
    
    # Categorical analysis
    categorical_cols = df.select_dtypes(include=['object']).columns
    overview['categorical_analysis'] = {}
    for col in categorical_cols:
        overview['categorical_analysis'][col] = {
            'unique_values': df[col].nunique(),
            'most_frequent': df[col].mode().iloc[0] if len(df[col].mode()) > 0 else None,
            'value_counts': df[col].value_counts().head().to_dict()
        }
    
    return overview

def get_descriptive_statistics(df):
    """Comprehensive descriptive statistics"""
    numeric_df = df.select_dtypes(include=[np.number])
    
    if len(numeric_df.columns) > 0:
        stats = numeric_df.describe()
        
        # Add additional statistics
        additional_stats = pd.DataFrame({
            'skewness': numeric_df.skew(),
            'kurtosis': numeric_df.kurtosis(),
            'variance': numeric_df.var()
        })
        
        return {
            'basic_stats': stats.to_dict(),
            'advanced_stats': additional_stats.to_dict()
        }
    else:
        return {"message": "No numeric columns found for statistical analysis"}

def get_correlation_analysis(df):
    """Correlation analysis with insights"""
    numeric_df = df.select_dtypes(include=[np.number])
    
    if len(numeric_df.columns) > 1:
        corr_matrix = numeric_df.corr()
        
        # Find strong correlations
        strong_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:
                    strong_correlations.append({
                        'var1': corr_matrix.columns[i],
                        'var2': corr_matrix.columns[j],
                        'correlation': corr_value
                    })
        
        return {
            'correlation_matrix': corr_matrix.to_dict(),
            'strong_correlations': strong_correlations
        }
    else:
        return {"message": "Need at least 2 numeric columns for correlation analysis"}

def get_distribution_analysis(df):
    """Distribution analysis for numeric columns"""
    numeric_df = df.select_dtypes(include=[np.number])
    
    distribution_analysis = {}
    
    for col in numeric_df.columns:
        distribution_analysis[col] = {
            'skewness': numeric_df[col].skew(),
            'kurtosis': numeric_df[col].kurtosis(),
            'normality_test': "approximately_normal" if abs(numeric_df[col].skew()) < 0.5 else "skewed",
            'quartiles': {
                'q1': numeric_df[col].quantile(0.25),
                'q2': numeric_df[col].quantile(0.5),
                'q3': numeric_df[col].quantile(0.75)
            }
        }
    
    return distribution_analysis

def get_outlier_analysis(df):
    """Outlier detection and analysis"""
    numeric_df = df.select_dtypes(include=[np.number])
    
    outlier_analysis = {}
    
    for col in numeric_df.columns:
        Q1 = numeric_df[col].quantile(0.25)
        Q3 = numeric_df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = numeric_df[(numeric_df[col] < lower_bound) | (numeric_df[col] > upper_bound)][col]
        
        outlier_analysis[col] = {
            'outlier_count': len(outliers),
            'outlier_percentage': (len(outliers) / len(numeric_df)) * 100,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'outlier_values': outliers.tolist()[:10]  # First 10 outliers
        }
    
    return outlier_analysis

def get_missing_data_analysis(df):
    """Comprehensive missing data analysis"""
    missing_analysis = {
        'total_missing': df.isnull().sum().sum(),
        'missing_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
        'columns_with_missing': df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
        'missing_patterns': df.isnull().sum().value_counts().to_dict()
    }
    
    return missing_analysis

def display_executive_summary_preview(summary_data, df, include_charts):
    """Display executive summary preview"""
    st.markdown("### 👀 Executive Summary Preview")
    
    # Header
    st.markdown(f"""
    # {summary_data['report_title']}
    **{summary_data['company_name']}**  
    *{summary_data['report_period']}*  
    *Prepared by: {summary_data['author_name']}*
    
    ---
    """)
    
    # Key metrics
    st.markdown("## 📊 Key Metrics")
    
    if summary_data['key_metrics']:
        cols = st.columns(len(summary_data['key_metrics']))
        for i, (metric, values) in enumerate(summary_data['key_metrics'].items()):
            with cols[i]:
                st.metric(metric, f"{values['total']:,.0f}", f"Avg: {values['average']:,.1f}")
    
    # Data overview
    st.markdown("## 📋 Data Overview")
    overview = summary_data['data_overview']
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Records", f"{overview['total_records']:,}")
    with col2:
        st.metric("📋 Features", overview['total_features'])
    with col3:
        st.metric("❓ Missing Values", overview['missing_values'])
    with col4:
        st.metric("💾 Memory (MB)", f"{overview['memory_usage']:.1f}")
    
    # Insights
    st.markdown("## 💡 Key Insights")
    for insight in summary_data['insights']:
        st.write(f"• {insight}")
    
    # Recommendations
    if summary_data['recommendations']:
        st.markdown("## 🎯 Recommendations")
        for rec in summary_data['recommendations']:
            st.write(f"• {rec}")
    
    # Charts
    if include_charts and summary_data['key_metrics']:
        st.markdown("## 📈 Key Visualizations")
        
        # Create summary chart
        metric_names = list(summary_data['key_metrics'].keys())
        metric_values = [summary_data['key_metrics'][m]['total'] for m in metric_names]
        
        fig = px.bar(x=metric_names, y=metric_values, title="Key Metrics Overview")
        st.plotly_chart(fig, use_container_width=True)

def display_detailed_analysis(analysis, df):
    """Display detailed analysis results"""
    st.markdown("### 📊 Detailed Analysis Results")
    
    for section, data in analysis.items():
        with st.expander(f"📋 {section.replace('_', ' ').title()}"):
            
            if section == "data_overview":
                st.write("**Dataset Shape:**", data['shape'])
                st.write("**Data Types:**")
                st.dataframe(pd.DataFrame(list(data['dtypes'].items()), columns=['Column', 'Type']))
                
            elif section == "descriptive_stats":
                if 'basic_stats' in data:
                    st.write("**Basic Statistics:**")
                    st.dataframe(pd.DataFrame(data['basic_stats']))
                    st.write("**Advanced Statistics:**")
                    st.dataframe(pd.DataFrame(data['advanced_stats']))
                else:
                    st.write(data['message'])
                    
            elif section == "correlation_analysis":
                if 'correlation_matrix' in data:
                    st.write("**Correlation Matrix:**")
                    corr_df = pd.DataFrame(data['correlation_matrix'])
                    fig = px.imshow(corr_df, title="Correlation Heatmap")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if data['strong_correlations']:
                        st.write("**Strong Correlations:**")
                        st.dataframe(pd.DataFrame(data['strong_correlations']))
                else:
                    st.write(data['message'])

def display_ai_insights(ai_insights):
    """Display AI-generated insights"""
    st.markdown("### 🤖 AI-Generated Insights")
    
    for category, insights in ai_insights.items():
        st.markdown(f"#### {category}")
        for insight in insights:
            st.write(f"• {insight}")
        st.markdown("---")

def build_custom_report(df, selected_components, custom_sections, template, color_scheme):
    """Build custom report based on selected components"""
    report_data = {
        'title': 'Custom Data Analysis Report',
        'template': template,
        'color_scheme': color_scheme,
        'components': {},
        'custom_sections': custom_sections
    }
    
    # Generate content for selected components
    for component in selected_components:
        if "Data Summary" in component:
            report_data['components']['data_summary'] = get_data_overview(df)
        elif "Charts & Visualizations" in component:
            report_data['components']['visualizations'] = generate_custom_charts(df)
        elif "Statistical Tables" in component:
            report_data['components']['statistics'] = get_descriptive_statistics(df)
        elif "Key Performance Indicators" in component:
            report_data['components']['kpis'] = calculate_kpis(df)
        elif "Data Quality Assessment" in component:
            report_data['components']['data_quality'] = assess_data_quality(df)
    
    return report_data

def generate_custom_charts(df):
    """Generate custom charts for report"""
    charts = {}
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    # Distribution charts for numeric columns
    if len(numeric_cols) > 0:
        charts['distributions'] = [col for col in numeric_cols[:3]]
    
    # Category charts
    if len(categorical_cols) > 0:
        charts['categories'] = [col for col in categorical_cols[:2]]
    
    return charts

def calculate_kpis(df):
    """Calculate key performance indicators"""
    kpis = {}
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols[:5]:  # Top 5 numeric columns
        kpis[col] = {
            'total': df[col].sum(),
            'average': df[col].mean(),
            'growth_rate': 0,  # Would need time series data
            'target_achievement': 100  # Would need target values
        }
    
    return kpis

def assess_data_quality(df):
    """Assess overall data quality"""
    assessment = {
        'completeness': ((len(df) * len(df.columns) - df.isnull().sum().sum()) / (len(df) * len(df.columns))) * 100,
        'uniqueness': (df.nunique().sum() / len(df)) * 100,
        'consistency': 100,  # Would need business rules
        'accuracy': 100,  # Would need validation rules
        'overall_score': 0
    }
    
    assessment['overall_score'] = (assessment['completeness'] + assessment['uniqueness'] + 
                                 assessment['consistency'] + assessment['accuracy']) / 4
    
    return assessment

def display_custom_report_preview(report_data, df):
    """Display custom report preview"""
    st.markdown("### 👀 Custom Report Preview")
    
    st.markdown(f"# {report_data['title']}")
    st.markdown(f"*Template: {report_data['template']} | Style: {report_data['color_scheme']}*")
    
    # Display components
    for component_name, component_data in report_data['components'].items():
        st.markdown(f"## {component_name.replace('_', ' ').title()}")
        
        if component_name == 'data_summary':
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Records", f"{component_data['total_records']:,}")
            with col2:
                st.metric("Features", component_data['total_features'])
            with col3:
                st.metric("Missing", component_data['missing_values'])
        
        elif component_name == 'kpis':
            cols = st.columns(len(component_data))
            for i, (kpi, values) in enumerate(component_data.items()):
                with cols[i]:
                    st.metric(kpi, f"{values['total']:,.0f}")
    
    # Custom sections
    for section in report_data['custom_sections']:
        st.markdown(f"## {section['title']}")
        st.write(section['content'])

def create_business_dashboard(df, dashboard_type, primary_kpis, secondary_metrics, breakdown_dimensions, target_audience):
    """Create business dashboard configuration"""
    dashboard_data = {
        'type': dashboard_type,
        'target_audience': target_audience,
        'primary_kpis': primary_kpis,
        'secondary_metrics': secondary_metrics,
        'breakdown_dimensions': breakdown_dimensions,
        'charts': generate_dashboard_charts(df, primary_kpis, breakdown_dimensions),
        'summary_stats': calculate_dashboard_stats(df, primary_kpis)
    }
    
    return dashboard_data

def generate_dashboard_charts(df, primary_kpis, breakdown_dimensions):
    """Generate charts for dashboard"""
    charts = []
    
    # KPI trend charts
    for kpi in primary_kpis[:2]:
        charts.append({
            'type': 'line',
            'title': f'{kpi} Trend',
            'data': {'x': list(range(len(df))), 'y': df[kpi].tolist()}
        })
    
    # Breakdown charts
    for dimension in breakdown_dimensions[:2]:
        if dimension in df.columns:
            charts.append({
                'type': 'bar',
                'title': f'Breakdown by {dimension}',
                'data': df.groupby(dimension)[primary_kpis[0]].sum().to_dict()
            })
    
    return charts

def calculate_dashboard_stats(df, primary_kpis):
    """Calculate summary statistics for dashboard"""
    stats = {}
    
    for kpi in primary_kpis:
        stats[kpi] = {
            'current': df[kpi].iloc[-1] if len(df) > 0 else 0,
            'total': df[kpi].sum(),
            'average': df[kpi].mean(),
            'change': 0  # Would need historical data
        }
    
    return stats

def display_dashboard_preview(dashboard_data, df):
    """Display dashboard preview"""
    st.markdown("### 💼 Business Dashboard Preview")
    
    st.markdown(f"# {dashboard_data['type']}")
    st.markdown(f"*Target Audience: {dashboard_data['target_audience']}*")
    
    # Primary KPIs
    st.markdown("## 🎯 Primary KPIs")
    
    cols = st.columns(len(dashboard_data['primary_kpis']))
    for i, kpi in enumerate(dashboard_data['primary_kpis']):
        with cols[i]:
            if kpi in dashboard_data['summary_stats']:
                stats = dashboard_data['summary_stats'][kpi]
                st.metric(kpi, f"{stats['current']:,.0f}", f"Total: {stats['total']:,.0f}")
    
    # Charts
    st.markdown("## 📊 Key Visualizations")
    
    for chart in dashboard_data['charts'][:4]:  # Show first 4 charts
        if chart['type'] == 'line':
            fig = px.line(x=chart['data']['x'], y=chart['data']['y'], title=chart['title'])
            st.plotly_chart(fig, use_container_width=True)
        elif chart['type'] == 'bar':
            fig = px.bar(x=list(chart['data'].keys()), y=list(chart['data'].values()), title=chart['title'])
            st.plotly_chart(fig, use_container_width=True)

def generate_downloadable_reports(report_data, df, report_type):
    """Generate downloadable report files"""
    st.markdown("### 📥 Download Reports")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # PDF Report
        if st.button("📄 Download PDF"):
            pdf_content = st.session_state.report_generator.generate_pdf_report(report_data, df)
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_content,
                file_name=f"{report_type}_report.pdf",
                mime="application/pdf"
            )
    
    with col2:
        # Excel Report
        if st.button("📊 Download Excel"):
            excel_content = st.session_state.report_generator.generate_excel_report(report_data, df)
            st.download_button(
                label="📊 Download Excel Report",
                data=excel_content,
                file_name=f"{report_type}_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    
    with col3:
        # PowerPoint Report
        if st.button("💼 Download PowerPoint"):
            ppt_content = st.session_state.report_generator.generate_powerpoint_report(report_data, df)
            st.download_button(
                label="💼 Download PowerPoint Report",
                data=ppt_content,
                file_name=f"{report_type}_presentation.pptx",
                mime="application/vnd.openxmlformats-officedocument.presentationml.presentation"
            )

def generate_dashboard_export(dashboard_data, df, format_type):
    """Generate dashboard exports"""
    if "Interactive HTML" in format_type:
        html_content = st.session_state.report_generator.generate_html_dashboard(dashboard_data, df)
        st.download_button(
            label="📊 Download HTML Dashboard",
            data=html_content,
            file_name="interactive_dashboard.html",
            mime="text/html"
        )
    
    elif "Excel Dashboard" in format_type:
        excel_content = st.session_state.report_generator.generate_excel_dashboard(dashboard_data, df)
        st.download_button(
            label="📊 Download Excel Dashboard",
            data=excel_content,
            file_name="business_dashboard.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

if __name__ == "__main__":
    main()
