import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import io
import base64
from datetime import datetime
import streamlit as st

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

try:
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.chart import BarChart, LineChart, PieChart, Reference
    from openpyxl.utils.dataframe import dataframe_to_rows
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False

class ReportGenerator:
    """Comprehensive report generation utility for data science projects"""
    
    def __init__(self):
        self.company_colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'accent': '#2ca02c',
            'neutral': '#7f7f7f'
        }
        
        self.report_templates = {
            'executive': {
                'sections': ['summary', 'key_metrics', 'insights', 'recommendations'],
                'charts_per_section': 2,
                'detail_level': 'high_level'
            },
            'technical': {
                'sections': ['methodology', 'analysis', 'results', 'appendix'],
                'charts_per_section': 4,
                'detail_level': 'detailed'
            },
            'business': {
                'sections': ['overview', 'performance', 'opportunities', 'action_items'],
                'charts_per_section': 3,
                'detail_level': 'business_focused'
            }
        }
    
    def generate_pdf_report(self, report_data: Dict[str, Any], df: pd.DataFrame) -> bytes:
        """Generate comprehensive PDF report"""
        
        if not REPORTLAB_AVAILABLE:
            raise ImportError("ReportLab is required for PDF generation. Please install with: pip install reportlab")
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
        
        # Define styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            alignment=TA_CENTER,
            spaceAfter=30
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2ca02c'),
            spaceBefore=20,
            spaceAfter=12
        )
        
        story = []
        
        # Title page
        story.append(Paragraph(report_data.get('title', 'Data Analysis Report'), title_style))
        story.append(Spacer(1, 20))
        story.append(Paragraph(f"Generated on {datetime.now().strftime('%B %d, %Y')}", styles['Normal']))
        story.append(Spacer(1, 30))
        
        # Executive Summary
        if 'executive_summary' in report_data:
            story.append(Paragraph("Executive Summary", heading_style))
            story.append(Paragraph(report_data['executive_summary'], styles['Normal']))
            story.append(Spacer(1, 20))
        
        # Dataset Overview
        story.append(Paragraph("Dataset Overview", heading_style))
        
        overview_data = [
            ['Metric', 'Value'],
            ['Total Records', f"{len(df):,}"],
            ['Total Features', f"{len(df.columns)}"],
            ['Missing Values', f"{df.isnull().sum().sum():,}"],
            ['Memory Usage', f"{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB"],
            ['Data Completeness', f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%"]
        ]
        
        overview_table = Table(overview_data)
        overview_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f77b4')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(overview_table)
        story.append(Spacer(1, 30))
        
        # Data Quality Assessment
        story.append(Paragraph("Data Quality Assessment", heading_style))
        
        # Calculate data quality metrics
        missing_by_column = df.isnull().sum()
        high_missing_cols = missing_by_column[missing_by_column > len(df) * 0.1].index.tolist()
        
        quality_text = f"""
        Data Completeness: {(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%<br/>
        Duplicate Records: {df.duplicated().sum():,} ({df.duplicated().sum() / len(df) * 100:.1f}%)<br/>
        Columns with >10% Missing Data: {len(high_missing_cols)}<br/>
        """
        
        if high_missing_cols:
            quality_text += f"High Missing Data Columns: {', '.join(high_missing_cols[:5])}<br/>"
        
        story.append(Paragraph(quality_text, styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Statistical Summary
        story.append(Paragraph("Statistical Summary", heading_style))
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats_df = df[numeric_cols].describe()
            
            # Create statistics table
            stats_data = [['Metric'] + stats_df.columns.tolist()]
            for idx in stats_df.index:
                row = [idx] + [f"{val:.2f}" if isinstance(val, (int, float)) else str(val) 
                              for val in stats_df.loc[idx].values]
                stats_data.append(row)
            
            stats_table = Table(stats_data)
            stats_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2ca02c')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey)
            ]))
            
            story.append(stats_table)
        else:
            story.append(Paragraph("No numeric columns found for statistical analysis.", styles['Normal']))
        
        story.append(PageBreak())
        
        # Key Insights
        if 'insights' in report_data:
            story.append(Paragraph("Key Insights", heading_style))
            
            insights = report_data['insights']
            if isinstance(insights, dict):
                for category, insight_list in insights.items():
                    story.append(Paragraph(f"<b>{category}</b>", styles['Heading3']))
                    for insight in insight_list:
                        story.append(Paragraph(f"• {insight}", styles['Normal']))
                    story.append(Spacer(1, 10))
            elif isinstance(insights, list):
                for insight in insights:
                    story.append(Paragraph(f"• {insight}", styles['Normal']))
            
            story.append(Spacer(1, 20))
        
        # Recommendations
        if 'recommendations' in report_data:
            story.append(Paragraph("Recommendations", heading_style))
            
            recommendations = report_data['recommendations']
            if isinstance(recommendations, list):
                for i, rec in enumerate(recommendations, 1):
                    story.append(Paragraph(f"{i}. {rec}", styles['Normal']))
                    story.append(Spacer(1, 8))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    
    def generate_excel_report(self, report_data: Dict[str, Any], df: pd.DataFrame) -> bytes:
        """Generate comprehensive Excel report with multiple sheets and charts"""
        
        if not OPENPYXL_AVAILABLE:
            raise ImportError("openpyxl is required for Excel generation. Please install with: pip install openpyxl")
        
        buffer = io.BytesIO()
        
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            
            # Sheet 1: Executive Summary
            self._create_excel_summary_sheet(writer, report_data, df)
            
            # Sheet 2: Raw Data
            df.to_excel(writer, sheet_name='Raw Data', index=False)
            
            # Sheet 3: Data Analysis
            self._create_excel_analysis_sheet(writer, df)
            
            # Sheet 4: Statistical Summary
            self._create_excel_statistics_sheet(writer, df)
            
            # Sheet 5: Data Quality Report
            self._create_excel_quality_sheet(writer, df)
            
            # Apply formatting
            self._format_excel_workbook(writer)
        
        buffer.seek(0)
        return buffer.getvalue()
    
    def generate_powerpoint_report(self, report_data: Dict[str, Any], df: pd.DataFrame) -> bytes:
        """Generate PowerPoint presentation"""
        
        if not PPTX_AVAILABLE:
            raise ImportError("python-pptx is required for PowerPoint generation. Please install with: pip install python-pptx")
        
        # Create presentation
        prs = Presentation()
        
        # Slide 1: Title slide
        self._create_ppt_title_slide(prs, report_data)
        
        # Slide 2: Executive Summary
        self._create_ppt_summary_slide(prs, report_data, df)
        
        # Slide 3: Data Overview
        self._create_ppt_data_overview_slide(prs, df)
        
        # Slide 4: Key Insights
        self._create_ppt_insights_slide(prs, report_data)
        
        # Slide 5: Recommendations
        self._create_ppt_recommendations_slide(prs, report_data)
        
        # Slide 6: Next Steps
        self._create_ppt_next_steps_slide(prs, report_data)
        
        # Save to buffer
        buffer = io.BytesIO()
        prs.save(buffer)
        buffer.seek(0)
        return buffer.getvalue()
    
    def generate_html_dashboard(self, dashboard_data: Dict[str, Any], df: pd.DataFrame) -> str:
        """Generate interactive HTML dashboard"""
        
        html_template = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Data Analysis Dashboard</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }}
                .header {{ background-color: #1f77b4; color: white; padding: 20px; text-align: center; margin-bottom: 30px; }}
                .dashboard-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; }}
                .card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                .metric {{ text-align: center; }}
                .metric-value {{ font-size: 2em; font-weight: bold; color: #1f77b4; }}
                .metric-label {{ color: #666; }}
                .chart-container {{ height: 400px; }}
                .footer {{ margin-top: 40px; text-align: center; color: #666; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{title}</h1>
                <p>Interactive Data Analysis Dashboard</p>
                <p>Generated on {date}</p>
            </div>
            
            <div class="dashboard-grid">
                {content}
            </div>
            
            <div class="footer">
                <p>Generated with AI-Powered Data Science Platform</p>
            </div>
            
            <script>
                {scripts}
            </script>
        </body>
        </html>
        """
        
        # Generate content cards
        content_cards = []
        scripts = []
        
        # Key metrics cards
        metrics = self._calculate_key_metrics(df)
        for i, (metric_name, metric_value) in enumerate(metrics.items()):
            card_html = f"""
            <div class="card metric">
                <div class="metric-value">{metric_value}</div>
                <div class="metric-label">{metric_name}</div>
            </div>
            """
            content_cards.append(card_html)
        
        # Chart placeholders (would need actual Plotly JSON for full implementation)
        chart_ids = ['chart1', 'chart2', 'chart3', 'chart4']
        for chart_id in chart_ids:
            card_html = f"""
            <div class="card">
                <div id="{chart_id}" class="chart-container"></div>
            </div>
            """
            content_cards.append(card_html)
            
            # Placeholder script for chart
            script = f"""
            Plotly.newPlot('{chart_id}', [{{
                x: [1, 2, 3, 4],
                y: [10, 11, 12, 13],
                type: 'scatter'
            }}], {{
                title: 'Sample Chart {chart_id[-1]}'
            }});
            """
            scripts.append(script)
        
        # Fill template
        html_content = html_template.format(
            title=dashboard_data.get('title', 'Data Analysis Dashboard'),
            date=datetime.now().strftime('%B %d, %Y'),
            content='\n'.join(content_cards),
            scripts='\n'.join(scripts)
        )
        
        return html_content
    
    def generate_excel_dashboard(self, dashboard_data: Dict[str, Any], df: pd.DataFrame) -> bytes:
        """Generate Excel dashboard with pivot tables and charts"""
        
        if not OPENPYXL_AVAILABLE:
            raise ImportError("openpyxl is required for Excel generation")
        
        buffer = io.BytesIO()
        
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            
            # Dashboard sheet
            self._create_excel_dashboard_sheet(writer, dashboard_data, df)
            
            # Data sheet
            df.to_excel(writer, sheet_name='Data', index=False)
            
            # Pivot analysis sheet
            self._create_excel_pivot_sheet(writer, df)
            
            # Apply dashboard formatting
            self._format_excel_dashboard(writer)
        
        buffer.seek(0)
        return buffer.getvalue()
    
    def generate_business_report(self, report_data: Dict[str, Any], df: pd.DataFrame, 
                               format_type: str = 'pdf') -> bytes:
        """Generate business-focused report"""
        
        # Enhance report data with business insights
        business_data = self._enhance_with_business_insights(report_data, df)
        
        if format_type == 'pdf':
            return self.generate_pdf_report(business_data, df)
        elif format_type == 'excel':
            return self.generate_excel_report(business_data, df)
        elif format_type == 'powerpoint':
            return self.generate_powerpoint_report(business_data, df)
        else:
            raise ValueError(f"Unsupported format: {format_type}")
    
    # Private helper methods
    
    def _create_excel_summary_sheet(self, writer, report_data: Dict[str, Any], df: pd.DataFrame):
        """Create executive summary sheet in Excel"""
        
        summary_data = {
            'Metric': [
                'Total Records',
                'Total Features', 
                'Missing Values',
                'Data Completeness',
                'Memory Usage (MB)',
                'Duplicate Records'
            ],
            'Value': [
                f"{len(df):,}",
                len(df.columns),
                f"{df.isnull().sum().sum():,}",
                f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%",
                f"{df.memory_usage(deep=True).sum() / 1024**2:.1f}",
                f"{df.duplicated().sum():,}"
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Executive Summary', index=False, startrow=2)
        
        # Add title
        worksheet = writer.sheets['Executive Summary']
        worksheet['A1'] = 'Executive Summary'
        worksheet['A1'].font = Font(size=16, bold=True)
    
    def _create_excel_analysis_sheet(self, writer, df: pd.DataFrame):
        """Create data analysis sheet with summaries"""
        
        analysis_data = []
        
        for column in df.columns:
            col_analysis = {
                'Column': column,
                'Data Type': str(df[column].dtype),
                'Unique Values': df[column].nunique(),
                'Missing Values': df[column].isnull().sum(),
                'Missing %': f"{(df[column].isnull().sum() / len(df)) * 100:.1f}%"
            }
            
            if df[column].dtype in ['int64', 'float64']:
                col_analysis.update({
                    'Mean': f"{df[column].mean():.2f}",
                    'Std': f"{df[column].std():.2f}",
                    'Min': f"{df[column].min():.2f}",
                    'Max': f"{df[column].max():.2f}"
                })
            else:
                col_analysis.update({
                    'Mean': 'N/A',
                    'Std': 'N/A', 
                    'Min': 'N/A',
                    'Max': 'N/A'
                })
            
            analysis_data.append(col_analysis)
        
        analysis_df = pd.DataFrame(analysis_data)
        analysis_df.to_excel(writer, sheet_name='Data Analysis', index=False)
    
    def _create_excel_statistics_sheet(self, writer, df: pd.DataFrame):
        """Create statistical summary sheet"""
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            stats_df = df[numeric_cols].describe()
            stats_df.to_excel(writer, sheet_name='Statistics')
        
        # Correlation matrix
        if len(numeric_cols) > 1:
            corr_df = df[numeric_cols].corr()
            corr_df.to_excel(writer, sheet_name='Correlations')
    
    def _create_excel_quality_sheet(self, writer, df: pd.DataFrame):
        """Create data quality assessment sheet"""
        
        quality_data = []
        
        for column in df.columns:
            missing_count = df[column].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            unique_count = df[column].nunique()
            unique_pct = (unique_count / len(df)) * 100
            
            quality_data.append({
                'Column': column,
                'Missing Count': missing_count,
                'Missing %': f"{missing_pct:.1f}%",
                'Unique Count': unique_count,
                'Unique %': f"{unique_pct:.1f}%",
                'Data Type': str(df[column].dtype),
                'Quality Score': self._calculate_column_quality_score(df[column])
            })
        
        quality_df = pd.DataFrame(quality_data)
        quality_df.to_excel(writer, sheet_name='Data Quality', index=False)
    
    def _format_excel_workbook(self, writer):
        """Apply formatting to Excel workbook"""
        
        # Define styles
        header_font = Font(bold=True, color='FFFFFF')
        header_fill = PatternFill(start_color='1F77B4', end_color='1F77B4', fill_type='solid')
        
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            
            # Format headers
            for cell in worksheet[1]:
                if cell.value:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = Alignment(horizontal='center')
            
            # Auto-adjust column widths
            for column in worksheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                
                adjusted_width = min(max_length + 2, 50)
                worksheet.column_dimensions[column_letter].width = adjusted_width
    
    def _create_ppt_title_slide(self, prs, report_data: Dict[str, Any]):
        """Create title slide for PowerPoint"""
        
        title_slide_layout = prs.slide_layouts[0]
        slide = prs.slides.add_slide(title_slide_layout)
        
        title = slide.shapes.title
        subtitle = slide.placeholders[1]
        
        title.text = report_data.get('title', 'Data Analysis Report')
        subtitle.text = f"Generated on {datetime.now().strftime('%B %d, %Y')}"
    
    def _create_ppt_summary_slide(self, prs, report_data: Dict[str, Any], df: pd.DataFrame):
        """Create executive summary slide"""
        
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        
        title = slide.shapes.title
        title.text = "Executive Summary"
        
        content = slide.placeholders[1]
        text_frame = content.text_frame
        text_frame.text = f"Dataset contains {len(df):,} records with {len(df.columns)} features"
        
        # Add key metrics
        p = text_frame.add_paragraph()
        p.text = f"Data completeness: {(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%"
        
        p = text_frame.add_paragraph()
        p.text = f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB"
    
    def _create_ppt_data_overview_slide(self, prs, df: pd.DataFrame):
        """Create data overview slide"""
        
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        
        title = slide.shapes.title
        title.text = "Data Overview"
        
        # Create content
        content = slide.placeholders[1]
        text_frame = content.text_frame
        
        numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
        categorical_cols = len(df.select_dtypes(include=['object']).columns)
        
        text_frame.text = f"• {numeric_cols} numeric features"
        
        p = text_frame.add_paragraph()
        p.text = f"• {categorical_cols} categorical features"
        
        p = text_frame.add_paragraph()
        p.text = f"• {df.duplicated().sum():,} duplicate records"
    
    def _create_ppt_insights_slide(self, prs, report_data: Dict[str, Any]):
        """Create insights slide"""
        
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        
        title = slide.shapes.title
        title.text = "Key Insights"
        
        content = slide.placeholders[1]
        text_frame = content.text_frame
        
        if 'insights' in report_data:
            insights = report_data['insights']
            if isinstance(insights, list):
                text_frame.text = f"• {insights[0]}" if insights else "• No specific insights available"
                
                for insight in insights[1:5]:  # Limit to 5 insights
                    p = text_frame.add_paragraph()
                    p.text = f"• {insight}"
        else:
            text_frame.text = "• Data analysis completed successfully"
    
    def _create_ppt_recommendations_slide(self, prs, report_data: Dict[str, Any]):
        """Create recommendations slide"""
        
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        
        title = slide.shapes.title
        title.text = "Recommendations"
        
        content = slide.placeholders[1]
        text_frame = content.text_frame
        
        if 'recommendations' in report_data:
            recommendations = report_data['recommendations']
            if isinstance(recommendations, list) and recommendations:
                text_frame.text = f"1. {recommendations[0]}"
                
                for i, rec in enumerate(recommendations[1:5], 2):  # Limit to 5 recommendations
                    p = text_frame.add_paragraph()
                    p.text = f"{i}. {rec}"
        else:
            text_frame.text = "1. Continue monitoring data quality"
            p = text_frame.add_paragraph()
            p.text = "2. Implement automated reporting"
    
    def _create_ppt_next_steps_slide(self, prs, report_data: Dict[str, Any]):
        """Create next steps slide"""
        
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        
        title = slide.shapes.title
        title.text = "Next Steps"
        
        content = slide.placeholders[1]
        text_frame = content.text_frame
        text_frame.text = "• Review findings with stakeholders"
        
        p = text_frame.add_paragraph()
        p.text = "• Implement recommended actions"
        
        p = text_frame.add_paragraph()
        p.text = "• Schedule follow-up analysis"
        
        p = text_frame.add_paragraph()
        p.text = "• Monitor key performance indicators"
    
    def _create_excel_dashboard_sheet(self, writer, dashboard_data: Dict[str, Any], df: pd.DataFrame):
        """Create dashboard sheet in Excel"""
        
        # Key metrics summary
        metrics = self._calculate_key_metrics(df)
        metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
        metrics_df.to_excel(writer, sheet_name='Dashboard', index=False, startrow=1, startcol=1)
        
        # Add dashboard title
        worksheet = writer.sheets['Dashboard']
        worksheet['B1'] = 'Key Metrics Dashboard'
        worksheet['B1'].font = Font(size=16, bold=True)
    
    def _create_excel_pivot_sheet(self, writer, df: pd.DataFrame):
        """Create pivot analysis sheet"""
        
        # Simple pivot analysis for categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(categorical_cols) > 0 and len(numeric_cols) > 0:
            # Create pivot table
            pivot_col = categorical_cols[0]
            value_col = numeric_cols[0]
            
            pivot_table = df.groupby(pivot_col)[value_col].agg(['count', 'mean', 'sum']).reset_index()
            pivot_table.to_excel(writer, sheet_name='Pivot Analysis', index=False)
    
    def _format_excel_dashboard(self, writer):
        """Format Excel dashboard"""
        
        worksheet = writer.sheets['Dashboard']
        
        # Apply conditional formatting and styles
        for row in worksheet.iter_rows(min_row=2, max_row=10, min_col=2, max_col=3):
            for cell in row:
                if cell.value and isinstance(cell.value, str) and cell.value.replace(',', '').replace('.', '').isdigit():
                    cell.number_format = '#,##0'
    
    def _calculate_key_metrics(self, df: pd.DataFrame) -> Dict[str, str]:
        """Calculate key metrics for dashboard"""
        
        return {
            'Total Records': f"{len(df):,}",
            'Total Features': f"{len(df.columns)}",
            'Missing Values': f"{df.isnull().sum().sum():,}",
            'Data Completeness': f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%",
            'Numeric Features': f"{len(df.select_dtypes(include=[np.number]).columns)}",
            'Categorical Features': f"{len(df.select_dtypes(include=['object']).columns)}"
        }
    
    def _calculate_column_quality_score(self, series: pd.Series) -> int:
        """Calculate quality score for a column"""
        
        score = 100
        
        # Penalize missing values
        missing_pct = (series.isnull().sum() / len(series)) * 100
        score -= missing_pct
        
        # Penalize low uniqueness (except for intentionally categorical)
        if series.dtype != 'object':
            unique_pct = (series.nunique() / len(series)) * 100
            if unique_pct < 1:  # Very low uniqueness
                score -= 20
        
        return max(0, int(score))
    
    def _enhance_with_business_insights(self, report_data: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
        """Enhance report with business-focused insights"""
        
        enhanced_data = report_data.copy()
        
        # Add business metrics
        enhanced_data['business_metrics'] = {
            'data_volume': f"{len(df):,} records",
            'data_velocity': "Real-time" if len(df) > 10000 else "Batch",
            'data_variety': f"{len(df.columns)} attributes",
            'data_quality_score': f"{self._calculate_overall_quality_score(df):.1f}/10"
        }
        
        # Add ROI potential
        enhanced_data['roi_potential'] = self._calculate_roi_potential(df)
        
        # Add actionable insights
        enhanced_data['actionable_insights'] = self._generate_actionable_insights(df)
        
        return enhanced_data
    
    def _calculate_overall_quality_score(self, df: pd.DataFrame) -> float:
        """Calculate overall data quality score"""
        
        completeness = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        uniqueness = (1 - df.duplicated().sum() / len(df)) * 100
        
        # Simple average (could be more sophisticated)
        return (completeness + uniqueness) / 20  # Scale to 0-10
    
    def _calculate_roi_potential(self, df: pd.DataFrame) -> Dict[str, str]:
        """Calculate potential ROI from data analysis"""
        
        # Simplified ROI calculation based on data characteristics
        data_size = len(df)
        feature_count = len(df.columns)
        
        if data_size > 100000 and feature_count > 20:
            roi_level = "High"
        elif data_size > 10000 and feature_count > 10:
            roi_level = "Medium"
        else:
            roi_level = "Low"
        
        return {
            'roi_level': roi_level,
            'automation_potential': "High" if data_size > 50000 else "Medium",
            'insight_value': "High" if feature_count > 15 else "Medium"
        }
    
    def _generate_actionable_insights(self, df: pd.DataFrame) -> List[str]:
        """Generate actionable business insights"""
        
        insights = []
        
        # Data volume insights
        if len(df) > 100000:
            insights.append("Large dataset suitable for machine learning and predictive analytics")
        
        # Missing data insights
        missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        if missing_pct > 20:
            insights.append("High missing data rate suggests need for data collection improvements")
        
        # Feature insights
        if len(df.columns) > 50:
            insights.append("Rich feature set enables comprehensive analysis and modeling")
        
        # Data quality insights
        if df.duplicated().sum() > len(df) * 0.1:
            insights.append("Significant duplicate data suggests need for data deduplication processes")
        
        return insights
