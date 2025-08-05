import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
import streamlit as st

class DataProcessor:
    """Comprehensive data processing utilities for data science workflows"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
    
    def analyze_dataset(self, df):
        """Comprehensive dataset analysis"""
        analysis = {
            'shape': df.shape,
            'dtypes': df.dtypes.to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist()
        }
        
        # Statistical summary for numeric columns
        if analysis['numeric_columns']:
            analysis['numeric_summary'] = df[analysis['numeric_columns']].describe().to_dict()
            
            # Skewness and kurtosis
            analysis['skewness'] = df[analysis['numeric_columns']].skew().to_dict()
            analysis['kurtosis'] = df[analysis['numeric_columns']].kurtosis().to_dict()
        
        # Categorical summary
        if analysis['categorical_columns']:
            analysis['categorical_summary'] = {}
            for col in analysis['categorical_columns']:
                analysis['categorical_summary'][col] = {
                    'unique_count': df[col].nunique(),
                    'most_frequent': df[col].mode().iloc[0] if len(df[col].mode()) > 0 else None,
                    'value_counts': df[col].value_counts().head().to_dict()
                }
        
        return analysis
    
    def get_cleaning_suggestions(self, df):
        """Generate intelligent data cleaning suggestions"""
        suggestions = []
        
        # Missing values
        missing_counts = df.isnull().sum()
        high_missing_cols = missing_counts[missing_counts > len(df) * 0.5].index.tolist()
        
        if high_missing_cols:
            suggestions.append({
                'action': f'Remove columns with >50% missing values: {", ".join(high_missing_cols)}',
                'type': 'remove_high_missing_columns',
                'columns': high_missing_cols,
                'key': 'remove_high_missing'
            })
        
        # Moderate missing values
        moderate_missing_cols = missing_counts[(missing_counts > 0) & (missing_counts <= len(df) * 0.5)].index.tolist()
        
        if moderate_missing_cols:
            suggestions.append({
                'action': f'Fill missing values in: {", ".join(moderate_missing_cols[:3])}{"..." if len(moderate_missing_cols) > 3 else ""}',
                'type': 'fill_missing_values',
                'columns': moderate_missing_cols,
                'key': 'fill_missing'
            })
        
        # Duplicate rows
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            suggestions.append({
                'action': f'Remove {duplicate_count} duplicate rows',
                'type': 'remove_duplicates',
                'count': duplicate_count,
                'key': 'remove_duplicates'
            })
        
        # Low variance columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        low_variance_cols = []
        
        for col in numeric_cols:
            if df[col].var() < 1e-10:  # Very low variance
                low_variance_cols.append(col)
        
        if low_variance_cols:
            suggestions.append({
                'action': f'Consider removing low-variance columns: {", ".join(low_variance_cols)}',
                'type': 'remove_low_variance',
                'columns': low_variance_cols,
                'key': 'remove_low_variance'
            })
        
        # Outliers detection
        outlier_cols = []
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
            
            if len(outliers) > len(df) * 0.05:  # More than 5% outliers
                outlier_cols.append(col)
        
        if outlier_cols:
            suggestions.append({
                'action': f'Handle outliers in: {", ".join(outlier_cols[:3])}{"..." if len(outlier_cols) > 3 else ""}',
                'type': 'handle_outliers',
                'columns': outlier_cols,
                'key': 'handle_outliers'
            })
        
        # Data type optimization
        type_suggestions = []
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if it can be converted to numeric
                try:
                    pd.to_numeric(df[col], errors='raise')
                    type_suggestions.append(col)
                except:
                    pass
        
        if type_suggestions:
            suggestions.append({
                'action': f'Convert to numeric: {", ".join(type_suggestions[:3])}{"..." if len(type_suggestions) > 3 else ""}',
                'type': 'optimize_dtypes',
                'columns': type_suggestions,
                'key': 'optimize_dtypes'
            })
        
        return suggestions
    
    def apply_cleaning(self, df, suggestion):
        """Apply a specific cleaning suggestion"""
        cleaned_df = df.copy()
        
        if suggestion['type'] == 'remove_high_missing_columns':
            cleaned_df = cleaned_df.drop(columns=suggestion['columns'])
            
        elif suggestion['type'] == 'fill_missing_values':
            for col in suggestion['columns']:
                if df[col].dtype in ['object', 'category']:
                    # Fill with mode for categorical
                    mode_value = df[col].mode().iloc[0] if len(df[col].mode()) > 0 else 'Unknown'
                    cleaned_df[col].fillna(mode_value, inplace=True)
                else:
                    # Fill with median for numeric
                    cleaned_df[col].fillna(df[col].median(), inplace=True)
                    
        elif suggestion['type'] == 'remove_duplicates':
            cleaned_df = cleaned_df.drop_duplicates()
            
        elif suggestion['type'] == 'remove_low_variance':
            cleaned_df = cleaned_df.drop(columns=suggestion['columns'])
            
        elif suggestion['type'] == 'handle_outliers':
            for col in suggestion['columns']:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                # Cap outliers instead of removing
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                cleaned_df[col] = cleaned_df[col].clip(lower=lower_bound, upper=upper_bound)
                
        elif suggestion['type'] == 'optimize_dtypes':
            for col in suggestion['columns']:
                try:
                    cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
                except:
                    pass
        
        return cleaned_df
    
    def generate_insights(self, df):
        """Generate AI-powered insights about the dataset"""
        insights = []
        
        # Dataset overview
        insights.append(f"Dataset contains {len(df):,} records with {len(df.columns)} variables")
        
        # Missing data insights
        missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        if missing_pct > 10:
            insights.append(f"High missing data rate ({missing_pct:.1f}%) - consider data quality improvements")
        elif missing_pct > 0:
            insights.append(f"Low missing data rate ({missing_pct:.1f}%) - good data quality")
        else:
            insights.append("Excellent data completeness - no missing values detected")
        
        # Data type distribution
        dtype_counts = df.dtypes.value_counts()
        numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
        categorical_cols = len(df.select_dtypes(include=['object']).columns)
        
        if numeric_cols > categorical_cols:
            insights.append(f"Numeric-heavy dataset ({numeric_cols} numeric vs {categorical_cols} categorical)")
        else:
            insights.append(f"Mixed data types ({numeric_cols} numeric, {categorical_cols} categorical)")
        
        # Correlation insights
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            corr_matrix = numeric_df.corr()
            high_corr_pairs = 0
            
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if abs(corr_matrix.iloc[i, j]) > 0.8:
                        high_corr_pairs += 1
            
            if high_corr_pairs > 0:
                insights.append(f"Found {high_corr_pairs} highly correlated variable pairs (r > 0.8)")
        
        # Outlier insights
        outlier_cols = []
        for col in numeric_df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
            
            if len(outliers) > len(df) * 0.05:  # More than 5% outliers
                outlier_cols.append(col)
        
        if outlier_cols:
            insights.append(f"Potential outliers detected in {len(outlier_cols)} variables")
        
        # Categorical insights
        categorical_df = df.select_dtypes(include=['object'])
        high_cardinality_cols = []
        
        for col in categorical_df.columns:
            if df[col].nunique() > len(df) * 0.8:  # High cardinality
                high_cardinality_cols.append(col)
        
        if high_cardinality_cols:
            insights.append(f"High cardinality detected in: {', '.join(high_cardinality_cols[:3])}")
        
        # Business insights based on common patterns
        potential_ids = [col for col in df.columns if any(word in col.lower() for word in ['id', 'key', 'index'])]
        if potential_ids:
            insights.append(f"Potential identifier columns detected: {', '.join(potential_ids[:3])}")
        
        date_like_cols = [col for col in df.columns if any(word in col.lower() for word in ['date', 'time', 'created', 'updated'])]
        if date_like_cols:
            insights.append(f"Temporal data detected: {', '.join(date_like_cols[:3])}")
        
        return insights
    
    def prepare_for_ml(self, df, target_column, test_size=0.2, random_state=42):
        """Prepare dataset for machine learning"""
        from sklearn.model_selection import train_test_split
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle missing values
        X_processed = self._handle_missing_values(X)
        
        # Encode categorical variables
        X_processed = self._encode_categorical_variables(X_processed)
        
        # Scale numeric variables
        X_processed = self._scale_numeric_variables(X_processed)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=test_size, random_state=random_state, stratify=y if y.dtype == 'object' else None
        )
        
        return X_train, X_test, y_train, y_test
    
    def _handle_missing_values(self, df):
        """Handle missing values in features"""
        df_processed = df.copy()
        
        # Numeric columns - fill with median
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            imputer_numeric = SimpleImputer(strategy='median')
            df_processed[numeric_cols] = imputer_numeric.fit_transform(df_processed[numeric_cols])
            self.imputers['numeric'] = imputer_numeric
        
        # Categorical columns - fill with most frequent
        categorical_cols = df_processed.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            imputer_categorical = SimpleImputer(strategy='most_frequent')
            df_processed[categorical_cols] = imputer_categorical.fit_transform(df_processed[categorical_cols])
            self.imputers['categorical'] = imputer_categorical
        
        return df_processed
    
    def _encode_categorical_variables(self, df):
        """Encode categorical variables"""
        df_processed = df.copy()
        categorical_cols = df_processed.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            # Use label encoding for high cardinality, one-hot for low cardinality
            if df_processed[col].nunique() > 10:
                # Label encoding for high cardinality
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                self.encoders[col] = le
            else:
                # One-hot encoding for low cardinality
                dummies = pd.get_dummies(df_processed[col], prefix=col, drop_first=True)
                df_processed = pd.concat([df_processed.drop(columns=[col]), dummies], axis=1)
        
        return df_processed
    
    def _scale_numeric_variables(self, df):
        """Scale numeric variables"""
        df_processed = df.copy()
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            scaler = StandardScaler()
            df_processed[numeric_cols] = scaler.fit_transform(df_processed[numeric_cols])
            self.scalers['standard'] = scaler
        
        return df_processed
    
    def detect_data_types(self, df):
        """Intelligently detect and suggest optimal data types"""
        suggestions = {}
        
        for col in df.columns:
            current_type = str(df[col].dtype)
            suggested_type = current_type
            confidence = 1.0
            
            if current_type == 'object':
                # Check if it's numeric
                try:
                    pd.to_numeric(df[col], errors='raise')
                    suggested_type = 'numeric'
                    confidence = 0.9
                except:
                    # Check if it's datetime
                    try:
                        pd.to_datetime(df[col], errors='raise')
                        suggested_type = 'datetime'
                        confidence = 0.8
                    except:
                        # Check if it's categorical
                        unique_ratio = df[col].nunique() / len(df)
                        if unique_ratio < 0.05:  # Less than 5% unique values
                            suggested_type = 'category'
                            confidence = 0.7
                        else:
                            suggested_type = 'text'
                            confidence = 0.6
            
            elif current_type in ['int64', 'float64']:
                # Check if it should be categorical
                unique_count = df[col].nunique()
                if unique_count <= 10 and unique_count < len(df) * 0.1:
                    suggested_type = 'category'
                    confidence = 0.8
            
            suggestions[col] = {
                'current_type': current_type,
                'suggested_type': suggested_type,
                'confidence': confidence,
                'unique_values': df[col].nunique(),
                'missing_values': df[col].isnull().sum()
            }
        
        return suggestions
    
    def optimize_memory_usage(self, df):
        """Optimize dataframe memory usage"""
        df_optimized = df.copy()
        
        # Optimize numeric columns
        numeric_cols = df_optimized.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_min = df_optimized[col].min()
            col_max = df_optimized[col].max()
            
            if df_optimized[col].dtype == 'int64':
                if col_min >= -128 and col_max <= 127:
                    df_optimized[col] = df_optimized[col].astype('int8')
                elif col_min >= -32768 and col_max <= 32767:
                    df_optimized[col] = df_optimized[col].astype('int16')
                elif col_min >= -2147483648 and col_max <= 2147483647:
                    df_optimized[col] = df_optimized[col].astype('int32')
                    
            elif df_optimized[col].dtype == 'float64':
                if col_min >= np.finfo(np.float32).min and col_max <= np.finfo(np.float32).max:
                    df_optimized[col] = df_optimized[col].astype('float32')
        
        # Optimize categorical columns
        categorical_cols = df_optimized.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            unique_count = df_optimized[col].nunique()
            total_count = len(df_optimized)
            
            if unique_count / total_count < 0.5:  # Less than 50% unique values
                df_optimized[col] = df_optimized[col].astype('category')
        
        return df_optimized
    
    def generate_feature_engineering_suggestions(self, df):
        """Suggest feature engineering opportunities"""
        suggestions = []
        
        # Date/time features
        datetime_cols = df.select_dtypes(include=['datetime64']).columns
        for col in datetime_cols:
            suggestions.append({
                'type': 'datetime_features',
                'column': col,
                'description': f'Extract date components (year, month, day, weekday) from {col}',
                'features': ['year', 'month', 'day', 'weekday', 'quarter']
            })
        
        # Numeric transformations
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            skewness = df[col].skew()
            
            if abs(skewness) > 1:
                suggestions.append({
                    'type': 'transformation',
                    'column': col,
                    'description': f'Apply log transformation to reduce skewness in {col}',
                    'transformation': 'log' if skewness > 0 else 'sqrt'
                })
        
        # Binning suggestions for continuous variables
        for col in numeric_cols:
            unique_count = df[col].nunique()
            if unique_count > 20:  # High cardinality numeric
                suggestions.append({
                    'type': 'binning',
                    'column': col,
                    'description': f'Create categorical bins for {col}',
                    'method': 'quantile'
                })
        
        # Interaction features
        if len(numeric_cols) > 1:
            suggestions.append({
                'type': 'interactions',
                'columns': numeric_cols[:5].tolist(),  # Top 5 numeric columns
                'description': 'Create interaction features between numeric variables',
                'methods': ['multiply', 'divide', 'add']
            })
        
        # Text features (if any text columns)
        text_cols = [col for col in df.select_dtypes(include=['object']).columns 
                    if df[col].astype(str).str.len().mean() > 10]  # Average length > 10 chars
        
        for col in text_cols:
            suggestions.append({
                'type': 'text_features',
                'column': col,
                'description': f'Extract text features from {col}',
                'features': ['length', 'word_count', 'uppercase_ratio']
            })
        
        return suggestions
    
    def create_data_profile_report(self, df):
        """Create a comprehensive data profiling report"""
        profile = {
            'overview': self.analyze_dataset(df),
            'quality_score': self._calculate_quality_score(df),
            'type_suggestions': self.detect_data_types(df),
            'cleaning_suggestions': self.get_cleaning_suggestions(df),
            'feature_engineering': self.generate_feature_engineering_suggestions(df),
            'memory_optimization': {
                'current_memory': df.memory_usage(deep=True).sum() / 1024**2,
                'optimized_memory': self.optimize_memory_usage(df).memory_usage(deep=True).sum() / 1024**2
            }
        }
        
        return profile
    
    def _calculate_quality_score(self, df):
        """Calculate overall data quality score (0-100)"""
        scores = []
        
        # Completeness score
        completeness = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        scores.append(completeness)
        
        # Uniqueness score (duplicate handling)
        uniqueness = (1 - df.duplicated().sum() / len(df)) * 100
        scores.append(uniqueness)
        
        # Consistency score (data type consistency)
        consistency_score = 80  # Base score, could be enhanced with business rules
        scores.append(consistency_score)
        
        # Validity score (based on reasonable value ranges)
        validity_score = 85  # Base score, could be enhanced with domain validation
        scores.append(validity_score)
        
        return np.mean(scores)
