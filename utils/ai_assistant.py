import os
import json
import pandas as pd
import numpy as np
from openai import OpenAI
import streamlit as st

class AIAssistant:
    """AI-powered assistant for data analysis and SQL generation"""
    
    def __init__(self):
        # the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
        # do not change this unless explicitly requested by the user
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            st.warning("⚠️ OpenAI API key not found. AI features will be limited.")
            self.client = None
        else:
            self.client = OpenAI(api_key=self.api_key)
        
        self.model = "gpt-4o"
    
    def natural_language_to_sql(self, user_query, columns, dtypes):
        """Convert natural language query to SQL"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        # Prepare context about the data
        columns_info = []
        for col in columns:
            dtype_str = str(dtypes.get(col, 'unknown'))
            columns_info.append(f"- {col} ({dtype_str})")
        
        columns_context = "\n".join(columns_info)
        
        system_prompt = f"""You are an expert SQL analyst. Convert natural language queries to SQL.

Available table: data_table
Columns:
{columns_context}

Rules:
1. Use table name 'data_table'
2. Generate valid SQL for the given columns
3. Handle data types appropriately
4. Use proper SQL syntax
5. Include appropriate LIMIT clauses for large results
6. Return only the SQL query, no explanations

Respond with only the SQL query."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            content = response.choices[0].message.content
            sql_query = content.strip() if content else ""
            
            # Clean up the response
            if sql_query.startswith("```sql"):
                sql_query = sql_query[6:]
            if sql_query.endswith("```"):
                sql_query = sql_query[:-3]
            
            return sql_query.strip()
            
        except Exception as e:
            raise Exception(f"Error generating SQL: {str(e)}")
    
    def optimize_sql_query(self, sql_query):
        """Optimize SQL query for better performance"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        system_prompt = """You are an expert SQL optimizer. Analyze the given SQL query and provide optimizations.

Provide your response as JSON with the following structure:
{
    "optimized_query": "optimized SQL query",
    "suggestions": ["list of optimization suggestions"]
}

Focus on:
1. Index usage
2. Query structure
3. Performance improvements
4. Best practices
5. Readable formatting"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Optimize this SQL query:\n\n{sql_query}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            result = json.loads(content) if content else {}
            return result
            
        except Exception as e:
            raise Exception(f"Error optimizing SQL: {str(e)}")
    
    def debug_sql_query(self, sql_query, error_message, available_columns):
        """Debug and fix SQL query issues"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        columns_str = ", ".join(available_columns)
        
        system_prompt = f"""You are an expert SQL debugger. Fix the problematic SQL query.

Available columns: {columns_str}
Table name: data_table

Provide your response as JSON:
{{
    "fixed_query": "corrected SQL query",
    "issues": ["list of issues found"],
    "fixes": ["list of fixes applied"]
}}

Common issues to check:
1. Column name typos
2. Syntax errors
3. Missing table references
4. Data type mismatches
5. Logical errors"""

        user_content = f"""Problematic SQL query:
{sql_query}

Error message:
{error_message}

Please identify and fix the issues."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            result = json.loads(content) if content else {}
            return result
            
        except Exception as e:
            raise Exception(f"Error debugging SQL: {str(e)}")
    
    def explain_sql_query(self, sql_query):
        """Explain what a SQL query does in plain English"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        system_prompt = """You are an expert SQL educator. Explain SQL queries in simple, clear language.

Break down the query into:
1. Main objective
2. Data sources
3. Filtering conditions
4. Grouping/aggregation
5. Sorting/limiting
6. Expected output

Use clear, non-technical language that business users can understand."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Explain this SQL query:\n\n{sql_query}"}
                ],
                temperature=0.3,
                max_tokens=800
            )
            
            content = response.choices[0].message.content
            return content.strip() if content else ""
            
        except Exception as e:
            raise Exception(f"Error explaining SQL: {str(e)}")
    
    def chat_with_data(self, user_query, dataframe, chat_history):
        """Intelligent chat about data analysis"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        # Prepare data context
        data_summary = self._get_data_summary(dataframe)
        
        # Prepare chat history context
        history_context = ""
        if chat_history:
            recent_history = chat_history[-5:]  # Last 5 messages
            for msg in recent_history:
                role = msg['role']
                content = msg['content'][:200]  # Truncate for context
                history_context += f"{role}: {content}\n"
        
        system_prompt = f"""You are an expert data scientist assistant. Help users analyze their data through conversational interface.

Current dataset summary:
{data_summary}

Recent conversation:
{history_context}

Guidelines:
1. Provide specific, actionable insights
2. Suggest relevant analysis approaches
3. Reference actual data patterns when possible
4. Use business-friendly language
5. Include emojis for better engagement
6. Offer follow-up questions or next steps
7. If asked to create visualizations, describe what charts would be useful

Be conversational, helpful, and insightful while staying focused on the data."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            content = response.choices[0].message.content
            return content.strip() if content else ""
            
        except Exception as e:
            raise Exception(f"Error in AI chat: {str(e)}")
    
    def generate_comprehensive_insights(self, dataframe, analysis_depth, focus_areas, industry_context):
        """Generate comprehensive AI insights about the dataset"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        # Prepare detailed data analysis
        data_analysis = self._perform_data_analysis(dataframe)
        
        depth_instructions = {
            "📊 Standard Analysis": "Provide key insights and patterns",
            "🔍 Deep Dive": "Provide detailed analysis with specific recommendations",
            "🚀 Comprehensive Audit": "Provide exhaustive analysis with strategic recommendations"
        }
        
        system_prompt = f"""You are a senior data scientist providing insights for a {industry_context} organization.

Analysis depth: {analysis_depth}
Focus areas: {', '.join(focus_areas)}

Dataset analysis:
{data_analysis}

{depth_instructions.get(analysis_depth, "Provide comprehensive insights")}

Provide response as JSON:
{{
    "🎯 Executive Summary": ["key insights for leadership"],
    "📊 Data Patterns": ["specific patterns found"],
    "💡 Business Opportunities": ["actionable opportunities"],
    "⚠️ Risk Factors": ["potential risks or concerns"],
    "🚀 Recommendations": ["specific next steps"],
    "📈 Performance Metrics": ["key metrics to monitor"]
}}

Focus on {industry_context} industry context and business value."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Generate comprehensive insights for this dataset focusing on: {', '.join(focus_areas)}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.5,
                max_tokens=2000
            )
            
            insights = json.loads(response.choices[0].message.content)
            return insights
            
        except Exception as e:
            raise Exception(f"Error generating insights: {str(e)}")
    
    def suggest_ml_models(self, dataframe, target_column, problem_type):
        """Suggest appropriate ML models based on data characteristics"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        data_characteristics = self._analyze_ml_readiness(dataframe, target_column)
        
        system_prompt = f"""You are an expert machine learning consultant. Recommend appropriate ML models.

Problem type: {problem_type}
Target variable: {target_column}

Data characteristics:
{data_characteristics}

Provide response as JSON:
{{
    "recommended_models": [
        {{
            "name": "model name",
            "reason": "why this model is suitable",
            "pros": ["list of advantages"],
            "cons": ["list of limitations"],
            "complexity": "low/medium/high"
        }}
    ],
    "data_preprocessing": ["required preprocessing steps"],
    "expected_performance": "performance expectations",
    "next_steps": ["immediate action items"]
}}

Consider data size, feature types, target distribution, and business requirements."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "Recommend the best ML models for this dataset"}
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
                max_tokens=1500
            )
            
            recommendations = json.loads(response.choices[0].message.content)
            return recommendations
            
        except Exception as e:
            raise Exception(f"Error suggesting ML models: {str(e)}")
    
    def generate_business_report_content(self, dataframe, report_type, industry_context):
        """Generate professional business report content"""
        if not self.client:
            raise Exception("OpenAI API key not configured")
        
        data_summary = self._get_detailed_data_summary(dataframe)
        
        system_prompt = f"""You are a senior business analyst creating a {report_type} report for a {industry_context} organization.

Dataset summary:
{data_summary}

Generate professional business content as JSON:
{{
    "executive_summary": "high-level overview for executives",
    "key_findings": ["major discoveries and insights"],
    "business_implications": ["what this means for the business"],
    "recommendations": ["specific actionable recommendations"],
    "risks_and_considerations": ["potential risks or limitations"],
    "next_steps": ["immediate and long-term actions"]
}}

Use professional business language appropriate for stakeholders. Focus on business value and actionable insights."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Generate {report_type} content focusing on business value"}
                ],
                response_format={"type": "json_object"},
                temperature=0.4,
                max_tokens=2000
            )
            
            report_content = json.loads(response.choices[0].message.content)
            return report_content
            
        except Exception as e:
            raise Exception(f"Error generating report content: {str(e)}")
    
    def _get_data_summary(self, df):
        """Get basic data summary for AI context"""
        summary = f"""
Dataset Overview:
- Shape: {df.shape[0]} rows × {df.shape[1]} columns
- Columns: {', '.join(df.columns.tolist())}
- Data types: {df.dtypes.value_counts().to_dict()}
- Missing values: {df.isnull().sum().sum()} total
        """
        
        # Add sample of numeric statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats = df[numeric_cols].describe()
            summary += f"\nNumeric statistics preview:\n{stats.head().to_string()}"
        
        # Add sample of categorical data
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            summary += f"\nCategorical columns: {', '.join(categorical_cols[:5])}"
            for col in categorical_cols[:3]:
                unique_count = df[col].nunique()
                summary += f"\n- {col}: {unique_count} unique values"
        
        return summary
    
    def _perform_data_analysis(self, df):
        """Perform comprehensive data analysis for AI insights"""
        analysis = f"""
Dataset Characteristics:
- Total Records: {len(df):,}
- Features: {len(df.columns)}
- Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB
- Completeness: {(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%

Data Quality Assessment:
- Missing Values: {df.isnull().sum().sum()} ({(df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%)
- Duplicates: {df.duplicated().sum()} ({(df.duplicated().sum() / len(df)) * 100:.1f}%)
        """
        
        # Numeric analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            analysis += f"\nNumeric Features ({len(numeric_cols)}):\n"
            for col in numeric_cols[:5]:
                skewness = df[col].skew()
                analysis += f"- {col}: range({df[col].min():.2f} to {df[col].max():.2f}), skew({skewness:.2f})\n"
        
        # Categorical analysis
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            analysis += f"\nCategorical Features ({len(categorical_cols)}):\n"
            for col in categorical_cols[:5]:
                unique_count = df[col].nunique()
                most_common = df[col].value_counts().index[0] if len(df[col].value_counts()) > 0 else "N/A"
                analysis += f"- {col}: {unique_count} unique values, most common: '{most_common}'\n"
        
        # Correlation insights
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_value = corr_matrix.iloc[i, j]
                    if abs(corr_value) > 0.7:
                        high_corr_pairs.append(f"{corr_matrix.columns[i]} ↔ {corr_matrix.columns[j]} ({corr_value:.2f})")
            
            if high_corr_pairs:
                analysis += f"\nStrong Correlations (|r| > 0.7):\n" + "\n".join(f"- {pair}" for pair in high_corr_pairs[:5])
        
        return analysis
    
    def _get_detailed_data_summary(self, df):
        """Get detailed data summary for report generation"""
        summary = f"""
Business Data Overview:
• Dataset Size: {len(df):,} records across {len(df.columns)} variables
• Data Completeness: {(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%
• Data Quality Score: {self._calculate_data_quality_score(df):.1f}/10
        """
        
        # Key metrics summary
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            total_values = df[numeric_cols].sum().sum()
            summary += f"\n• Total Quantitative Value: {total_values:,.0f}"
            summary += f"\n• Key Metrics Available: {len(numeric_cols)} numeric measures"
        
        # Business dimensions
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            summary += f"\n• Business Dimensions: {len(categorical_cols)} categorical variables"
            for col in categorical_cols[:3]:
                summary += f"\n  - {col}: {df[col].nunique()} distinct values"
        
        return summary
    
    def _analyze_ml_readiness(self, df, target_column):
        """Analyze dataset readiness for machine learning"""
        characteristics = f"""
ML Readiness Assessment:
- Dataset Size: {len(df)} samples × {len(df.columns)-1} features
- Target Variable: {target_column}
- Target Type: {df[target_column].dtype}
- Target Distribution: {df[target_column].value_counts().head().to_dict()}
        """
        
        # Feature analysis
        numeric_features = len(df.select_dtypes(include=[np.number]).columns) - 1  # Exclude target
        categorical_features = len(df.select_dtypes(include=['object']).columns)
        
        characteristics += f"""
- Numeric Features: {numeric_features}
- Categorical Features: {categorical_features}
- Missing Values: {df.isnull().sum().sum()} ({(df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%)
- Feature-to-Sample Ratio: 1:{len(df)/len(df.columns):.1f}
        """
        
        # Data quality indicators
        if df[target_column].dtype in ['object', 'category']:
            class_balance = df[target_column].value_counts(normalize=True)
            min_class_pct = class_balance.min() * 100
            characteristics += f"\n- Class Balance: Most rare class {min_class_pct:.1f}%"
        
        return characteristics
    
    def _calculate_data_quality_score(self, df):
        """Calculate overall data quality score (0-10)"""
        # Completeness score
        completeness = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 3
        
        # Uniqueness score (lower duplicate rate = higher score)
        uniqueness = (1 - df.duplicated().sum() / len(df)) * 2
        
        # Consistency score (simplified - based on data types)
        consistency = 2  # Base score for type consistency
        
        # Coverage score (number of records vs features)
        if len(df) > len(df.columns) * 10:
            coverage = 3
        elif len(df) > len(df.columns) * 5:
            coverage = 2
        else:
            coverage = 1
        
        return min(10, completeness + uniqueness + consistency + coverage)
