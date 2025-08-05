import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Optional, Tuple, Any

class VisualizationEngine:
    """Advanced visualization engine for interactive data exploration"""
    
    def __init__(self):
        self.color_palettes = {
            'professional': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'],
            'modern': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57'],
            'corporate': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#592941'],
            'vibrant': ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
        }
        self.default_layout = {
            'template': 'plotly_white',
            'font': {'family': 'Arial, sans-serif', 'size': 12},
            'margin': {'l': 50, 'r': 50, 't': 50, 'b': 50}
        }
    
    def create_overview_dashboard(self, df: pd.DataFrame) -> Dict[str, go.Figure]:
        """Create an overview dashboard with key visualizations"""
        charts = {}
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # 1. Data Quality Overview
        charts['data_quality'] = self._create_data_quality_chart(df)
        
        # 2. Distribution of numeric variables
        if len(numeric_cols) > 0:
            charts['distributions'] = self._create_distribution_grid(df, numeric_cols[:6])
        
        # 3. Categorical breakdown
        if len(categorical_cols) > 0:
            charts['categorical'] = self._create_categorical_overview(df, categorical_cols[:4])
        
        # 4. Correlation heatmap
        if len(numeric_cols) > 1:
            charts['correlation'] = self._create_correlation_heatmap(df, numeric_cols)
        
        # 5. Missing data pattern
        charts['missing_data'] = self._create_missing_data_chart(df)
        
        return charts
    
    def create_trend_analysis(self, df: pd.DataFrame, date_column: str, 
                            value_columns: List[str], groupby_column: Optional[str] = None) -> go.Figure:
        """Create trend analysis visualization"""
        
        if date_column not in df.columns:
            raise ValueError(f"Date column '{date_column}' not found in DataFrame")
        
        # Ensure date column is datetime
        if df[date_column].dtype != 'datetime64[ns]':
            df[date_column] = pd.to_datetime(df[date_column])
        
        # Sort by date
        df_sorted = df.sort_values(date_column)
        
        fig = go.Figure()
        
        if groupby_column and groupby_column in df.columns:
            # Group by category
            groups = df_sorted[groupby_column].unique()
            colors = self.color_palettes['professional']
            
            for i, group in enumerate(groups[:10]):  # Limit to 10 groups
                group_data = df_sorted[df_sorted[groupby_column] == group]
                
                for j, col in enumerate(value_columns):
                    if col in group_data.columns:
                        fig.add_trace(go.Scatter(
                            x=group_data[date_column],
                            y=group_data[col],
                            mode='lines+markers',
                            name=f'{group} - {col}',
                            line=dict(color=colors[i % len(colors)]),
                            opacity=0.8
                        ))
        else:
            # Single trend lines
            colors = self.color_palettes['modern']
            
            for i, col in enumerate(value_columns):
                if col in df_sorted.columns:
                    fig.add_trace(go.Scatter(
                        x=df_sorted[date_column],
                        y=df_sorted[col],
                        mode='lines+markers',
                        name=col,
                        line=dict(color=colors[i % len(colors)], width=3),
                        marker=dict(size=6)
                    ))
        
        fig.update_layout(
            title=f"Trend Analysis - {', '.join(value_columns)}",
            xaxis_title=date_column,
            yaxis_title="Values",
            hovermode='x unified',
            **self.default_layout
        )
        
        return fig
    
    def create_comparative_analysis(self, df: pd.DataFrame, category_column: str, 
                                  value_column: str, chart_type: str = 'bar') -> go.Figure:
        """Create comparative analysis between categories"""
        
        if category_column not in df.columns or value_column not in df.columns:
            raise ValueError("Specified columns not found in DataFrame")
        
        # Aggregate data
        agg_data = df.groupby(category_column)[value_column].agg(['sum', 'mean', 'count']).reset_index()
        agg_data = agg_data.sort_values('sum', ascending=False).head(15)  # Top 15 categories
        
        if chart_type == 'bar':
            fig = px.bar(
                agg_data, 
                x=category_column, 
                y='sum',
                title=f'{value_column} by {category_column}',
                color='sum',
                color_continuous_scale='Blues'
            )
            
            fig.update_layout(
                xaxis_tickangle=-45,
                **self.default_layout
            )
            
        elif chart_type == 'pie':
            fig = px.pie(
                agg_data,
                values='sum',
                names=category_column,
                title=f'{value_column} Distribution by {category_column}'
            )
            
        elif chart_type == 'sunburst':
            # For sunburst, we need hierarchical data
            fig = px.sunburst(
                agg_data,
                path=[category_column],
                values='sum',
                title=f'{value_column} Breakdown by {category_column}'
            )
            
        else:  # Default to horizontal bar
            fig = px.bar(
                agg_data,
                x='sum',
                y=category_column,
                orientation='h',
                title=f'{value_column} by {category_column}',
                color='sum',
                color_continuous_scale='Viridis'
            )
        
        return fig
    
    def create_distribution_analysis(self, df: pd.DataFrame, columns: List[str]) -> go.Figure:
        """Create comprehensive distribution analysis"""
        
        numeric_columns = [col for col in columns if col in df.columns and df[col].dtype in ['int64', 'float64']]
        
        if not numeric_columns:
            raise ValueError("No numeric columns found for distribution analysis")
        
        # Create subplots
        rows = (len(numeric_columns) + 1) // 2
        fig = make_subplots(
            rows=rows,
            cols=2,
            subplot_titles=numeric_columns,
            specs=[[{"secondary_y": True}, {"secondary_y": True}] for _ in range(rows)]
        )
        
        colors = self.color_palettes['vibrant']
        
        for i, col in enumerate(numeric_columns):
            row = (i // 2) + 1
            col_pos = (i % 2) + 1
            
            # Histogram
            fig.add_trace(
                go.Histogram(
                    x=df[col],
                    name=f'{col} Distribution',
                    nbinsx=30,
                    opacity=0.7,
                    marker_color=colors[i % len(colors)]
                ),
                row=row, col=col_pos
            )
            
            # Add statistical annotations
            mean_val = df[col].mean()
            median_val = df[col].median()
            
            fig.add_vline(
                x=mean_val,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Mean: {mean_val:.2f}",
                row=row, col=col_pos
            )
            
            fig.add_vline(
                x=median_val,
                line_dash="dot",
                line_color="blue",
                annotation_text=f"Median: {median_val:.2f}",
                row=row, col=col_pos
            )
        
        fig.update_layout(
            title="Distribution Analysis",
            showlegend=False,
            height=300 * rows,
            **self.default_layout
        )
        
        return fig
    
    def create_correlation_network(self, df: pd.DataFrame, threshold: float = 0.5) -> go.Figure:
        """Create a network visualization of correlations"""
        
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            raise ValueError("Need at least 2 numeric columns for correlation network")
        
        # Calculate correlations
        corr_matrix = numeric_df.corr()
        
        # Create network data
        nodes = []
        edges = []
        
        # Add nodes
        for i, col in enumerate(corr_matrix.columns):
            nodes.append({
                'id': i,
                'label': col,
                'size': 20,
                'color': self.color_palettes['modern'][i % len(self.color_palettes['modern'])]
            })
        
        # Add edges for correlations above threshold
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) >= threshold:
                    edges.append({
                        'from': i,
                        'to': j,
                        'weight': abs(corr_value),
                        'color': 'red' if corr_value < 0 else 'blue',
                        'width': abs(corr_value) * 5
                    })
        
        # Create network plot using scatter and lines
        fig = go.Figure()
        
        # Position nodes in a circle
        n_nodes = len(nodes)
        angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
        x_pos = np.cos(angles)
        y_pos = np.sin(angles)
        
        # Add edges
        for edge in edges:
            from_idx = edge['from']
            to_idx = edge['to']
            
            fig.add_trace(go.Scatter(
                x=[x_pos[from_idx], x_pos[to_idx]],
                y=[y_pos[from_idx], y_pos[to_idx]],
                mode='lines',
                line=dict(color=edge['color'], width=edge['width']),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # Add nodes
        fig.add_trace(go.Scatter(
            x=x_pos,
            y=y_pos,
            mode='markers+text',
            marker=dict(
                size=[node['size'] for node in nodes],
                color=[node['color'] for node in nodes],
                line=dict(width=2, color='white')
            ),
            text=[node['label'] for node in nodes],
            textposition='middle center',
            showlegend=False
        ))
        
        fig.update_layout(
            title=f"Correlation Network (threshold: {threshold})",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            **self.default_layout
        )
        
        return fig
    
    def create_outlier_detection_chart(self, df: pd.DataFrame, columns: List[str]) -> go.Figure:
        """Create outlier detection visualization"""
        
        numeric_columns = [col for col in columns if col in df.columns and df[col].dtype in ['int64', 'float64']]
        
        if not numeric_columns:
            raise ValueError("No numeric columns found for outlier detection")
        
        fig = make_subplots(
            rows=len(numeric_columns),
            cols=2,
            subplot_titles=[f'{col} - Box Plot' for col in numeric_columns] + 
                          [f'{col} - Scatter Plot' for col in numeric_columns],
            specs=[[{"colspan": 1}, {"colspan": 1}] for _ in numeric_columns]
        )
        
        colors = self.color_palettes['corporate']
        
        for i, col in enumerate(numeric_columns):
            # Box plot
            fig.add_trace(
                go.Box(
                    y=df[col],
                    name=col,
                    marker_color=colors[i % len(colors)],
                    boxpoints='outliers'
                ),
                row=i+1, col=1
            )
            
            # Scatter plot with outliers highlighted
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            normal_points = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
            
            # Normal points
            fig.add_trace(
                go.Scatter(
                    x=normal_points.index,
                    y=normal_points[col],
                    mode='markers',
                    name=f'{col} Normal',
                    marker=dict(color=colors[i % len(colors)], size=6),
                    opacity=0.6
                ),
                row=i+1, col=2
            )
            
            # Outlier points
            if len(outliers) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=outliers.index,
                        y=outliers[col],
                        mode='markers',
                        name=f'{col} Outliers',
                        marker=dict(color='red', size=8, symbol='x'),
                    ),
                    row=i+1, col=2
                )
        
        fig.update_layout(
            title="Outlier Detection Analysis",
            height=400 * len(numeric_columns),
            showlegend=True,
            **self.default_layout
        )
        
        return fig
    
    def create_advanced_scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                                   color_col: Optional[str] = None, size_col: Optional[str] = None,
                                   animation_col: Optional[str] = None) -> go.Figure:
        """Create advanced scatter plot with multiple dimensions"""
        
        required_cols = [x_col, y_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Create the scatter plot
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col if color_col and color_col in df.columns else None,
            size=size_col if size_col and size_col in df.columns else None,
            animation_frame=animation_col if animation_col and animation_col in df.columns else None,
            hover_data=df.columns.tolist(),
            title=f'{y_col} vs {x_col}'
        )
        
        # Add trend line
        if df[x_col].dtype in ['int64', 'float64'] and df[y_col].dtype in ['int64', 'float64']:
            # Calculate correlation
            correlation = df[x_col].corr(df[y_col])
            
            # Add trendline
            z = np.polyfit(df[x_col].dropna(), df[y_col].dropna(), 1)
            p = np.poly1d(z)
            
            fig.add_trace(go.Scatter(
                x=df[x_col],
                y=p(df[x_col]),
                mode='lines',
                name=f'Trend (r={correlation:.3f})',
                line=dict(color='red', dash='dash')
            ))
        
        fig.update_layout(**self.default_layout)
        
        return fig
    
    def create_time_series_decomposition(self, df: pd.DataFrame, date_col: str, 
                                       value_col: str, freq: str = 'D') -> go.Figure:
        """Create time series decomposition visualization"""
        
        if date_col not in df.columns or value_col not in df.columns:
            raise ValueError("Specified columns not found in DataFrame")
        
        # Prepare time series data
        ts_data = df.copy()
        ts_data[date_col] = pd.to_datetime(ts_data[date_col])
        ts_data = ts_data.sort_values(date_col).set_index(date_col)
        
        # Resample to specified frequency
        ts_resampled = ts_data[value_col].resample(freq).mean().fillna(method='ffill')
        
        # Simple decomposition (trend and seasonal components)
        # Calculate rolling trend
        window = min(30, len(ts_resampled) // 4)
        trend = ts_resampled.rolling(window=window, center=True).mean()
        
        # Calculate seasonal component (simple method)
        detrended = ts_resampled - trend
        seasonal = detrended.groupby(detrended.index.dayofyear).transform('mean')
        
        # Calculate residual
        residual = ts_resampled - trend - seasonal
        
        # Create subplots
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=['Original', 'Trend', 'Seasonal', 'Residual'],
            shared_xaxes=True,
            vertical_spacing=0.05
        )
        
        # Original series
        fig.add_trace(
            go.Scatter(x=ts_resampled.index, y=ts_resampled.values, 
                      name='Original', line=dict(color='blue')),
            row=1, col=1
        )
        
        # Trend
        fig.add_trace(
            go.Scatter(x=trend.index, y=trend.values, 
                      name='Trend', line=dict(color='red')),
            row=2, col=1
        )
        
        # Seasonal
        fig.add_trace(
            go.Scatter(x=seasonal.index, y=seasonal.values, 
                      name='Seasonal', line=dict(color='green')),
            row=3, col=1
        )
        
        # Residual
        fig.add_trace(
            go.Scatter(x=residual.index, y=residual.values, 
                      name='Residual', line=dict(color='purple')),
            row=4, col=1
        )
        
        fig.update_layout(
            title=f'Time Series Decomposition - {value_col}',
            height=800,
            showlegend=False,
            **self.default_layout
        )
        
        return fig
    
    def _create_data_quality_chart(self, df: pd.DataFrame) -> go.Figure:
        """Create data quality overview chart"""
        quality_metrics = []
        
        for col in df.columns:
            missing_pct = (df[col].isnull().sum() / len(df)) * 100
            unique_pct = (df[col].nunique() / len(df)) * 100
            
            quality_metrics.append({
                'Column': col,
                'Missing %': missing_pct,
                'Unique %': unique_pct,
                'Data Type': str(df[col].dtype)
            })
        
        quality_df = pd.DataFrame(quality_metrics)
        
        fig = go.Figure()
        
        # Missing values bar
        fig.add_trace(go.Bar(
            name='Missing %',
            x=quality_df['Column'],
            y=quality_df['Missing %'],
            marker_color='red',
            opacity=0.7
        ))
        
        # Unique values bar
        fig.add_trace(go.Bar(
            name='Unique %',
            x=quality_df['Column'],
            y=quality_df['Unique %'],
            marker_color='blue',
            opacity=0.7
        ))
        
        fig.update_layout(
            title='Data Quality Overview',
            xaxis_title='Columns',
            yaxis_title='Percentage',
            barmode='group',
            xaxis_tickangle=-45,
            **self.default_layout
        )
        
        return fig
    
    def _create_distribution_grid(self, df: pd.DataFrame, columns: List[str]) -> go.Figure:
        """Create grid of distribution plots"""
        rows = (len(columns) + 2) // 3
        cols = min(3, len(columns))
        
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=columns
        )
        
        colors = self.color_palettes['modern']
        
        for i, col in enumerate(columns):
            row = (i // 3) + 1
            col_pos = (i % 3) + 1
            
            fig.add_trace(
                go.Histogram(
                    x=df[col],
                    name=col,
                    nbinsx=20,
                    marker_color=colors[i % len(colors)],
                    opacity=0.7
                ),
                row=row, col=col_pos
            )
        
        fig.update_layout(
            title='Distribution Overview',
            showlegend=False,
            height=300 * rows,
            **self.default_layout
        )
        
        return fig
    
    def _create_categorical_overview(self, df: pd.DataFrame, columns: List[str]) -> go.Figure:
        """Create overview of categorical variables"""
        rows = (len(columns) + 1) // 2
        cols = min(2, len(columns))
        
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=columns,
            specs=[[{"type": "xy"}, {"type": "xy"}] for _ in range(rows)]
        )
        
        colors = self.color_palettes['vibrant']
        
        for i, col in enumerate(columns):
            row = (i // 2) + 1
            col_pos = (i % 2) + 1
            
            value_counts = df[col].value_counts().head(10)
            
            fig.add_trace(
                go.Bar(
                    x=value_counts.index,
                    y=value_counts.values,
                    name=col,
                    marker_color=colors[i % len(colors)]
                ),
                row=row, col=col_pos
            )
        
        fig.update_layout(
            title='Categorical Variables Overview',
            showlegend=False,
            height=300 * rows,
            **self.default_layout
        )
        
        return fig
    
    def _create_correlation_heatmap(self, df: pd.DataFrame, columns: List[str]) -> go.Figure:
        """Create correlation heatmap"""
        corr_matrix = df[columns].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmin=-1,
            zmax=1,
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='Correlation Matrix',
            **self.default_layout
        )
        
        return fig
    
    def _create_missing_data_chart(self, df: pd.DataFrame) -> go.Figure:
        """Create missing data pattern visualization"""
        missing_data = df.isnull().sum().sort_values(ascending=False)
        missing_data = missing_data[missing_data > 0]
        
        if len(missing_data) == 0:
            # No missing data
            fig = go.Figure()
            fig.add_annotation(
                text="No Missing Data Found",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=20)
            )
        else:
            fig = go.Figure(data=go.Bar(
                x=missing_data.index,
                y=missing_data.values,
                marker_color='orange'
            ))
            
            fig.update_layout(
                title='Missing Data by Column',
                xaxis_title='Columns',
                yaxis_title='Missing Count',
                xaxis_tickangle=-45
            )
        
        fig.update_layout(**self.default_layout)
        
        return fig
    
    def export_chart(self, fig: go.Figure, filename: str, format: str = 'html') -> str:
        """Export chart to various formats"""
        if format == 'html':
            return fig.to_html(filename, include_plotlyjs='cdn')
        elif format == 'png':
            return fig.write_image(filename, format='png')
        elif format == 'pdf':
            return fig.write_image(filename, format='pdf')
        elif format == 'svg':
            return fig.write_image(filename, format='svg')
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def create_custom_chart_builder(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Provide chart building utilities"""
        return {
            'available_charts': [
                'scatter', 'line', 'bar', 'histogram', 'box', 'violin',
                'heatmap', 'pie', 'sunburst', 'treemap', 'funnel'
            ],
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
            'color_palettes': list(self.color_palettes.keys()),
            'chart_templates': ['plotly', 'plotly_white', 'plotly_dark', 'ggplot2', 'seaborn']
        }
