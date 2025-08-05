import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           mean_squared_error, mean_absolute_error, r2_score,
                           classification_report, confusion_matrix, roc_auc_score)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, RFE
import joblib
import streamlit as st
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

class MLEngine:
    """Comprehensive machine learning engine for automated model selection and training"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_selectors = {}
        self.trained_models = {}
        self.model_metrics = {}
        
        # Initialize model configurations
        self._initialize_model_configs()
    
    def _initialize_model_configs(self):
        """Initialize available models and their configurations"""
        
        # Classification models
        self.classification_models = {
            'Random Forest': {
                'model': RandomForestClassifier,
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                },
                'complexity': 'medium'
            },
            'Logistic Regression': {
                'model': LogisticRegression,
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                },
                'complexity': 'low'
            },
            'Support Vector Machine': {
                'model': SVC,
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear', 'poly'],
                    'gamma': ['scale', 'auto']
                },
                'complexity': 'high'
            },
            'Decision Tree': {
                'model': DecisionTreeClassifier,
                'params': {
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'criterion': ['gini', 'entropy']
                },
                'complexity': 'low'
            },
            'K-Nearest Neighbors': {
                'model': KNeighborsClassifier,
                'params': {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                },
                'complexity': 'low'
            },
            'Naive Bayes': {
                'model': GaussianNB,
                'params': {},
                'complexity': 'low'
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier,
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                },
                'complexity': 'high'
            }
        }
        
        # Regression models
        self.regression_models = {
            'Random Forest': {
                'model': RandomForestRegressor,
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                },
                'complexity': 'medium'
            },
            'Linear Regression': {
                'model': LinearRegression,
                'params': {},
                'complexity': 'low'
            },
            'Ridge Regression': {
                'model': Ridge,
                'params': {
                    'alpha': [0.1, 1, 10, 100]
                },
                'complexity': 'low'
            },
            'Lasso Regression': {
                'model': Lasso,
                'params': {
                    'alpha': [0.1, 1, 10, 100]
                },
                'complexity': 'low'
            },
            'Support Vector Regression': {
                'model': SVR,
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear', 'poly'],
                    'gamma': ['scale', 'auto']
                },
                'complexity': 'high'
            },
            'Decision Tree': {
                'model': DecisionTreeRegressor,
                'params': {
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                },
                'complexity': 'low'
            },
            'K-Nearest Neighbors': {
                'model': KNeighborsRegressor,
                'params': {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                },
                'complexity': 'low'
            },
            'Gradient Boosting': {
                'model': GradientBoostingRegressor,
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                },
                'complexity': 'high'
            }
        }
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            self.classification_models['XGBoost'] = {
                'model': xgb.XGBClassifier,
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                },
                'complexity': 'high'
            }
            
            self.regression_models['XGBoost'] = {
                'model': xgb.XGBRegressor,
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                },
                'complexity': 'high'
            }
    
    def analyze_dataset_for_ml(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Analyze dataset characteristics for ML readiness"""
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        analysis = {
            'dataset_shape': df.shape,
            'target_column': target_column,
            'target_type': str(df[target_column].dtype),
            'problem_type': self._determine_problem_type(df, target_column),
            'feature_count': len(df.columns) - 1,
            'sample_count': len(df),
            'missing_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum()
        }
        
        # Target analysis
        if analysis['problem_type'] == 'classification':
            analysis['target_distribution'] = df[target_column].value_counts().to_dict()
            analysis['class_balance'] = df[target_column].value_counts(normalize=True).to_dict()
            analysis['num_classes'] = df[target_column].nunique()
        else:
            analysis['target_stats'] = {
                'mean': df[target_column].mean(),
                'std': df[target_column].std(),
                'min': df[target_column].min(),
                'max': df[target_column].max(),
                'skewness': df[target_column].skew()
            }
        
        # Feature analysis
        features = df.drop(columns=[target_column])
        analysis['feature_types'] = {
            'numeric': len(features.select_dtypes(include=[np.number]).columns),
            'categorical': len(features.select_dtypes(include=['object']).columns),
            'datetime': len(features.select_dtypes(include=['datetime64']).columns)
        }
        
        # Data quality assessment
        analysis['data_quality'] = self._assess_data_quality(df, target_column)
        
        # ML readiness score
        analysis['ml_readiness_score'] = self._calculate_ml_readiness_score(analysis)
        
        return analysis
    
    def recommend_models(self, dataset_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Recommend appropriate ML models based on dataset characteristics"""
        
        problem_type = dataset_analysis['problem_type']
        sample_count = dataset_analysis['sample_count']
        feature_count = dataset_analysis['feature_count']
        
        if problem_type == 'classification':
            available_models = self.classification_models
        else:
            available_models = self.regression_models
        
        recommendations = []
        
        for model_name, model_config in available_models.items():
            recommendation = {
                'name': model_name,
                'complexity': model_config['complexity'],
                'suitability_score': 0,
                'pros': [],
                'cons': [],
                'recommended_for': []
            }
            
            # Calculate suitability score based on dataset characteristics
            score = self._calculate_model_suitability(
                model_name, model_config, dataset_analysis
            )
            recommendation['suitability_score'] = score
            
            # Add model-specific pros and cons
            recommendation.update(self._get_model_pros_cons(model_name, dataset_analysis))
            
            recommendations.append(recommendation)
        
        # Sort by suitability score
        recommendations.sort(key=lambda x: x['suitability_score'], reverse=True)
        
        return recommendations
    
    def prepare_data_for_training(self, df: pd.DataFrame, target_column: str,
                                feature_selection_method: str = 'auto',
                                scaling_method: str = 'standard',
                                handle_categorical: str = 'auto') -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for ML training with comprehensive preprocessing"""
        
        # Separate features and target
        X = df.drop(columns=[target_column]).copy()
        y = df[target_column].copy()
        
        # Handle missing values
        X = self._handle_missing_values(X)
        
        # Handle categorical variables
        X = self._handle_categorical_variables(X, method=handle_categorical)
        
        # Feature scaling
        X = self._scale_features(X, method=scaling_method)
        
        # Feature selection
        if feature_selection_method != 'none':
            X = self._select_features(X, y, method=feature_selection_method)
        
        return X, y
    
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                   problem_type: str, hyperparameter_tuning: bool = True,
                   cv_folds: int = 5) -> Dict[str, Any]:
        """Train a specific ML model with optional hyperparameter tuning"""
        
        if problem_type == 'classification':
            model_configs = self.classification_models
        else:
            model_configs = self.regression_models
        
        if model_name not in model_configs:
            raise ValueError(f"Model '{model_name}' not available for {problem_type}")
        
        model_config = model_configs[model_name]
        
        if hyperparameter_tuning and model_config['params']:
            # Grid search for hyperparameter tuning
            model = model_config['model']()
            
            grid_search = GridSearchCV(
                model,
                model_config['params'],
                cv=cv_folds,
                scoring='accuracy' if problem_type == 'classification' else 'r2',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
        else:
            # Train with default parameters
            best_model = model_config['model']()
            best_model.fit(X_train, y_train)
            best_params = {}
            
            # Calculate cross-validation score
            scores = cross_val_score(
                best_model, X_train, y_train, cv=cv_folds,
                scoring='accuracy' if problem_type == 'classification' else 'r2'
            )
            best_score = scores.mean()
        
        # Store the trained model
        model_id = f"{model_name}_{problem_type}"
        self.trained_models[model_id] = {
            'model': best_model,
            'model_name': model_name,
            'problem_type': problem_type,
            'best_params': best_params,
            'cv_score': best_score,
            'feature_names': X_train.columns.tolist()
        }
        
        return {
            'model_id': model_id,
            'model': best_model,
            'best_params': best_params,
            'cv_score': best_score,
            'feature_names': X_train.columns.tolist()
        }
    
    def evaluate_model(self, model_id: str, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Comprehensive model evaluation"""
        
        if model_id not in self.trained_models:
            raise ValueError(f"Model '{model_id}' not found in trained models")
        
        model_info = self.trained_models[model_id]
        model = model_info['model']
        problem_type = model_info['problem_type']
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        evaluation = {
            'model_id': model_id,
            'model_name': model_info['model_name'],
            'problem_type': problem_type,
            'predictions': y_pred,
            'cv_score': model_info['cv_score']
        }
        
        if problem_type == 'classification':
            # Classification metrics
            evaluation.update({
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted'),
                'recall': recall_score(y_test, y_pred, average='weighted'),
                'f1_score': f1_score(y_test, y_pred, average='weighted'),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            })
            
            # ROC AUC for binary classification
            if len(np.unique(y_test)) == 2:
                try:
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    evaluation['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
                except:
                    evaluation['roc_auc'] = None
        
        else:
            # Regression metrics
            evaluation.update({
                'mse': mean_squared_error(y_test, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'mae': mean_absolute_error(y_test, y_pred),
                'r2_score': r2_score(y_test, y_pred)
            })
            
            # Additional regression metrics
            evaluation['mape'] = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            evaluation['residuals'] = (y_test - y_pred).tolist()
        
        # Feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            feature_importance = dict(zip(
                model_info['feature_names'],
                model.feature_importances_
            ))
            evaluation['feature_importance'] = feature_importance
        
        # Model interpretability with SHAP (if available)
        if SHAP_AVAILABLE and len(X_test) <= 100:  # Limit for performance
            try:
                explainer = shap.Explainer(model)
                shap_values = explainer(X_test.head(50))  # First 50 samples
                evaluation['shap_values'] = shap_values.values.tolist()
                evaluation['shap_feature_names'] = X_test.columns.tolist()
            except:
                evaluation['shap_values'] = None
        
        # Store evaluation results
        self.model_metrics[model_id] = evaluation
        
        return evaluation
    
    def compare_models(self, model_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple trained models"""
        
        if not model_ids:
            raise ValueError("No model IDs provided for comparison")
        
        comparison = {
            'models': [],
            'best_model': None,
            'comparison_metric': None
        }
        
        # Determine comparison metric based on problem type
        first_model = self.model_metrics[model_ids[0]]
        problem_type = first_model['problem_type']
        
        if problem_type == 'classification':
            comparison_metric = 'accuracy'
        else:
            comparison_metric = 'r2_score'
        
        comparison['comparison_metric'] = comparison_metric
        
        # Collect model performance data
        best_score = -float('inf') if problem_type == 'regression' else 0
        best_model_id = None
        
        for model_id in model_ids:
            if model_id not in self.model_metrics:
                continue
            
            metrics = self.model_metrics[model_id]
            score = metrics.get(comparison_metric, 0)
            
            model_summary = {
                'model_id': model_id,
                'model_name': metrics['model_name'],
                'score': score,
                'cv_score': metrics['cv_score']
            }
            
            # Add problem-specific metrics
            if problem_type == 'classification':
                model_summary.update({
                    'precision': metrics.get('precision', 0),
                    'recall': metrics.get('recall', 0),
                    'f1_score': metrics.get('f1_score', 0)
                })
            else:
                model_summary.update({
                    'rmse': metrics.get('rmse', float('inf')),
                    'mae': metrics.get('mae', float('inf'))
                })
            
            comparison['models'].append(model_summary)
            
            # Track best model
            if score > best_score:
                best_score = score
                best_model_id = model_id
        
        comparison['best_model'] = best_model_id
        
        # Sort models by performance
        comparison['models'].sort(
            key=lambda x: x['score'],
            reverse=True
        )
        
        return comparison
    
    def auto_ml_pipeline(self, df: pd.DataFrame, target_column: str,
                        test_size: float = 0.2, max_models: int = 5,
                        time_limit_minutes: int = 30) -> Dict[str, Any]:
        """Automated ML pipeline that tries multiple models and returns the best"""
        
        import time
        start_time = time.time()
        
        # Analyze dataset
        dataset_analysis = self.analyze_dataset_for_ml(df, target_column)
        
        # Get model recommendations
        model_recommendations = self.recommend_models(dataset_analysis)
        top_models = model_recommendations[:max_models]
        
        # Prepare data
        X, y = self.prepare_data_for_training(df, target_column)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42,
            stratify=y if dataset_analysis['problem_type'] == 'classification' else None
        )
        
        # Train and evaluate models
        results = {
            'dataset_analysis': dataset_analysis,
            'model_recommendations': model_recommendations,
            'trained_models': [],
            'best_model': None,
            'training_time': 0,
            'comparison': None
        }
        
        trained_model_ids = []
        
        for model_rec in top_models:
            # Check time limit
            elapsed_time = (time.time() - start_time) / 60
            if elapsed_time > time_limit_minutes:
                break
            
            try:
                # Train model
                training_result = self.train_model(
                    model_rec['name'],
                    X_train,
                    y_train,
                    dataset_analysis['problem_type'],
                    hyperparameter_tuning=True
                )
                
                # Evaluate model
                evaluation = self.evaluate_model(
                    training_result['model_id'],
                    X_test,
                    y_test
                )
                
                results['trained_models'].append({
                    'training_result': training_result,
                    'evaluation': evaluation
                })
                
                trained_model_ids.append(training_result['model_id'])
                
            except Exception as e:
                st.warning(f"Failed to train {model_rec['name']}: {str(e)}")
                continue
        
        # Compare models and select best
        if trained_model_ids:
            comparison = self.compare_models(trained_model_ids)
            results['comparison'] = comparison
            results['best_model'] = comparison['best_model']
        
        results['training_time'] = (time.time() - start_time) / 60
        
        return results
    
    def make_predictions(self, model_id: str, X_new: pd.DataFrame,
                        return_probabilities: bool = False) -> Dict[str, Any]:
        """Make predictions using a trained model"""
        
        if model_id not in self.trained_models:
            raise ValueError(f"Model '{model_id}' not found in trained models")
        
        model_info = self.trained_models[model_id]
        model = model_info['model']
        
        # Make predictions
        predictions = model.predict(X_new)
        
        result = {
            'predictions': predictions.tolist(),
            'model_id': model_id,
            'model_name': model_info['model_name']
        }
        
        # Add probabilities for classification
        if (model_info['problem_type'] == 'classification' and 
            return_probabilities and hasattr(model, 'predict_proba')):
            
            probabilities = model.predict_proba(X_new)
            result['probabilities'] = probabilities.tolist()
            result['class_names'] = model.classes_.tolist()
        
        return result
    
    def save_model(self, model_id: str, filepath: str) -> bool:
        """Save a trained model to disk"""
        
        if model_id not in self.trained_models:
            raise ValueError(f"Model '{model_id}' not found in trained models")
        
        try:
            model_data = {
                'model': self.trained_models[model_id]['model'],
                'model_info': self.trained_models[model_id],
                'scalers': self.scalers,
                'encoders': self.encoders
            }
            
            joblib.dump(model_data, filepath)
            return True
            
        except Exception as e:
            st.error(f"Failed to save model: {str(e)}")
            return False
    
    def load_model(self, filepath: str, model_id: str) -> bool:
        """Load a trained model from disk"""
        
        try:
            model_data = joblib.load(filepath)
            
            self.trained_models[model_id] = model_data['model_info']
            self.scalers = model_data.get('scalers', {})
            self.encoders = model_data.get('encoders', {})
            
            return True
            
        except Exception as e:
            st.error(f"Failed to load model: {str(e)}")
            return False
    
    def get_model_insights(self, model_id: str) -> Dict[str, Any]:
        """Get detailed insights about a trained model"""
        
        if model_id not in self.trained_models:
            raise ValueError(f"Model '{model_id}' not found")
        
        model_info = self.trained_models[model_id]
        model = model_info['model']
        
        insights = {
            'model_name': model_info['model_name'],
            'problem_type': model_info['problem_type'],
            'parameters': model.get_params(),
            'feature_count': len(model_info['feature_names']),
            'feature_names': model_info['feature_names']
        }
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            feature_importance = dict(zip(
                model_info['feature_names'],
                model.feature_importances_
            ))
            insights['feature_importance'] = sorted(
                feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )
        
        # Model complexity insights
        if hasattr(model, 'tree_'):
            # Decision tree based models
            insights['tree_depth'] = model.tree_.max_depth
            insights['n_leaves'] = model.tree_.n_leaves
        
        elif hasattr(model, 'n_estimators'):
            # Ensemble models
            insights['n_estimators'] = model.n_estimators
        
        # Performance metrics if available
        if model_id in self.model_metrics:
            metrics = self.model_metrics[model_id]
            insights['performance_metrics'] = {
                k: v for k, v in metrics.items()
                if k not in ['predictions', 'residuals', 'shap_values']
            }
        
        return insights
    
    # Private helper methods
    
    def _determine_problem_type(self, df: pd.DataFrame, target_column: str) -> str:
        """Determine if the problem is classification or regression"""
        
        target_dtype = df[target_column].dtype
        unique_values = df[target_column].nunique()
        total_values = len(df[target_column])
        
        # Check if target is categorical
        if target_dtype == 'object' or target_dtype.name == 'category':
            return 'classification'
        
        # Check if target has few unique values (likely classification)
        if unique_values <= 10 and unique_values < total_values * 0.05:
            return 'classification'
        
        # Otherwise, assume regression
        return 'regression'
    
    def _assess_data_quality(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Assess data quality for ML readiness"""
        
        features = df.drop(columns=[target_column])
        
        quality = {
            'missing_data_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
            'duplicate_percentage': (df.duplicated().sum() / len(df)) * 100,
            'feature_variance': features.select_dtypes(include=[np.number]).var().to_dict(),
            'categorical_cardinality': {
                col: df[col].nunique()
                for col in features.select_dtypes(include=['object']).columns
            }
        }
        
        # Overall quality score
        score = 100
        if quality['missing_data_percentage'] > 20:
            score -= 30
        elif quality['missing_data_percentage'] > 10:
            score -= 15
        
        if quality['duplicate_percentage'] > 10:
            score -= 20
        
        quality['overall_score'] = max(0, score)
        
        return quality
    
    def _calculate_ml_readiness_score(self, analysis: Dict[str, Any]) -> float:
        """Calculate ML readiness score (0-100)"""
        
        score = 50  # Base score
        
        # Sample size factor
        sample_count = analysis['sample_count']
        if sample_count > 10000:
            score += 20
        elif sample_count > 1000:
            score += 15
        elif sample_count > 100:
            score += 10
        else:
            score -= 10
        
        # Feature count factor
        feature_count = analysis['feature_count']
        if 5 <= feature_count <= 50:
            score += 10
        elif feature_count > 100:
            score -= 5
        
        # Data quality factor
        data_quality = analysis['data_quality']['overall_score']
        score += (data_quality - 70) * 0.3
        
        # Problem type factor
        if analysis['problem_type'] == 'classification':
            if 'num_classes' in analysis and 2 <= analysis['num_classes'] <= 10:
                score += 10
        
        return max(0, min(100, score))
    
    def _calculate_model_suitability(self, model_name: str, model_config: Dict[str, Any],
                                   dataset_analysis: Dict[str, Any]) -> float:
        """Calculate how suitable a model is for the given dataset"""
        
        score = 50  # Base score
        sample_count = dataset_analysis['sample_count']
        feature_count = dataset_analysis['feature_count']
        complexity = model_config['complexity']
        
        # Adjust score based on dataset size and model complexity
        if complexity == 'low':
            if sample_count < 1000:
                score += 20
            elif sample_count < 10000:
                score += 10
        elif complexity == 'medium':
            if 1000 <= sample_count <= 50000:
                score += 20
            else:
                score += 5
        else:  # high complexity
            if sample_count > 10000:
                score += 20
            elif sample_count > 1000:
                score += 10
            else:
                score -= 10
        
        # Feature count considerations
        if feature_count > 100 and model_name in ['Random Forest', 'XGBoost']:
            score += 10
        
        # Model-specific adjustments
        if model_name == 'Logistic Regression' and feature_count > 1000:
            score += 15  # Good for high-dimensional data
        
        if model_name == 'Naive Bayes' and dataset_analysis['problem_type'] == 'classification':
            score += 10  # Good baseline for classification
        
        return max(0, min(100, score))
    
    def _get_model_pros_cons(self, model_name: str, dataset_analysis: Dict[str, Any]) -> Dict[str, List[str]]:
        """Get pros and cons for a specific model"""
        
        pros_cons = {
            'Random Forest': {
                'pros': ['Handles mixed data types', 'Provides feature importance', 'Robust to overfitting'],
                'cons': ['Can be slow on large datasets', 'Less interpretable than single trees'],
                'recommended_for': ['Mixed data types', 'Feature importance needed', 'Robust predictions']
            },
            'Logistic Regression': {
                'pros': ['Fast training and prediction', 'Highly interpretable', 'No hyperparameter tuning needed'],
                'cons': ['Assumes linear relationships', 'Can struggle with complex patterns'],
                'recommended_for': ['Linear relationships', 'Need interpretability', 'Baseline model']
            },
            'Support Vector Machine': {
                'pros': ['Effective in high dimensions', 'Memory efficient', 'Versatile with different kernels'],
                'cons': ['Slow on large datasets', 'Sensitive to feature scaling', 'No probability estimates'],
                'recommended_for': ['High-dimensional data', 'Small to medium datasets', 'Non-linear patterns']
            },
            'XGBoost': {
                'pros': ['Excellent performance', 'Handles missing values', 'Built-in regularization'],
                'cons': ['Requires hyperparameter tuning', 'Can overfit', 'Complex to interpret'],
                'recommended_for': ['Competitions', 'Structured data', 'Performance critical']
            },
            'Decision Tree': {
                'pros': ['Highly interpretable', 'No feature scaling needed', 'Handles non-linear relationships'],
                'cons': ['Prone to overfitting', 'Unstable', 'Biased toward features with more levels'],
                'recommended_for': ['Need interpretability', 'Mixed data types', 'Rule extraction']
            },
            'Linear Regression': {
                'pros': ['Simple and interpretable', 'Fast', 'No hyperparameters'],
                'cons': ['Assumes linear relationships', 'Sensitive to outliers', 'Limited complexity'],
                'recommended_for': ['Linear relationships', 'Baseline model', 'Need interpretability']
            }
        }
        
        return pros_cons.get(model_name, {
            'pros': ['General purpose model'],
            'cons': ['May require tuning'],
            'recommended_for': ['General use cases']
        })
    
    def _handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in features"""
        
        X_processed = X.copy()
        
        for column in X_processed.columns:
            if X_processed[column].isnull().sum() > 0:
                if X_processed[column].dtype in ['object', 'category']:
                    # Fill categorical with mode
                    mode_value = X_processed[column].mode()
                    fill_value = mode_value.iloc[0] if len(mode_value) > 0 else 'Unknown'
                    X_processed[column].fillna(fill_value, inplace=True)
                else:
                    # Fill numeric with median
                    X_processed[column].fillna(X_processed[column].median(), inplace=True)
        
        return X_processed
    
    def _handle_categorical_variables(self, X: pd.DataFrame, method: str = 'auto') -> pd.DataFrame:
        """Handle categorical variables through encoding"""
        
        X_processed = X.copy()
        categorical_columns = X_processed.select_dtypes(include=['object']).columns
        
        for column in categorical_columns:
            unique_count = X_processed[column].nunique()
            
            if method == 'auto':
                # Choose encoding method based on cardinality
                if unique_count > 10:
                    # Label encoding for high cardinality
                    le = LabelEncoder()
                    X_processed[column] = le.fit_transform(X_processed[column].astype(str))
                    self.encoders[column] = le
                else:
                    # One-hot encoding for low cardinality
                    dummies = pd.get_dummies(X_processed[column], prefix=column, drop_first=True)
                    X_processed = pd.concat([X_processed.drop(columns=[column]), dummies], axis=1)
            
            elif method == 'label':
                le = LabelEncoder()
                X_processed[column] = le.fit_transform(X_processed[column].astype(str))
                self.encoders[column] = le
            
            elif method == 'onehot':
                dummies = pd.get_dummies(X_processed[column], prefix=column, drop_first=True)
                X_processed = pd.concat([X_processed.drop(columns=[column]), dummies], axis=1)
        
        return X_processed
    
    def _scale_features(self, X: pd.DataFrame, method: str = 'standard') -> pd.DataFrame:
        """Scale numerical features"""
        
        X_processed = X.copy()
        numeric_columns = X_processed.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) > 0 and method != 'none':
            if method == 'standard':
                scaler = StandardScaler()
            elif method == 'minmax':
                scaler = MinMaxScaler()
            else:
                return X_processed
            
            X_processed[numeric_columns] = scaler.fit_transform(X_processed[numeric_columns])
            self.scalers[method] = scaler
        
        return X_processed
    
    def _select_features(self, X: pd.DataFrame, y: pd.Series, method: str = 'auto') -> pd.DataFrame:
        """Select important features"""
        
        if method == 'none' or len(X.columns) <= 10:
            return X
        
        if method == 'auto':
            # Choose method based on problem type and feature count
            if len(X.columns) > 50:
                method = 'univariate'
            else:
                method = 'rfe'
        
        if method == 'univariate':
            # Univariate feature selection
            k = min(20, len(X.columns) // 2)  # Select top 20 or half of features
            
            if self._determine_problem_type(pd.concat([X, y], axis=1), y.name) == 'classification':
                selector = SelectKBest(score_func=f_classif, k=k)
            else:
                selector = SelectKBest(score_func=f_regression, k=k)
            
            X_selected = pd.DataFrame(
                selector.fit_transform(X, y),
                columns=X.columns[selector.get_support()],
                index=X.index
            )
            
            self.feature_selectors['univariate'] = selector
            
        elif method == 'rfe':
            # Recursive feature elimination
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            
            if self._determine_problem_type(pd.concat([X, y], axis=1), y.name) == 'classification':
                estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            else:
                estimator = RandomForestRegressor(n_estimators=50, random_state=42)
            
            n_features = min(15, len(X.columns) // 2)  # Select top 15 or half of features
            selector = RFE(estimator, n_features_to_select=n_features)
            
            X_selected = pd.DataFrame(
                selector.fit_transform(X, y),
                columns=X.columns[selector.get_support()],
                index=X.index
            )
            
            self.feature_selectors['rfe'] = selector
        
        else:
            X_selected = X
        
        return X_selected
