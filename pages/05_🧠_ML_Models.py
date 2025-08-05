import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import plotly.express as px
import plotly.graph_objects as go
from utils.ml_engine import MLEngine
import joblib

st.set_page_config(page_title="🧠 ML Models", page_icon="🧠", layout="wide")

def main():
    st.title("🧠 Machine Learning Models")
    st.markdown("### Intelligent model recommendations and automated training 🚀")
    
    # Initialize ML engine
    if 'ml_engine' not in st.session_state:
        st.session_state.ml_engine = MLEngine()
    
    # Check if data is available
    if st.session_state.data is None:
        st.warning("📤 No data loaded. Please upload data first from the Data Upload page.")
        return
    
    df = st.session_state.data
    
    # ML workflow tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Model Selection", 
        "⚙️ Data Preparation", 
        "🚀 Model Training", 
        "📊 Model Evaluation", 
        "🔮 Predictions"
    ])
    
    with tab1:
        model_selection(df)
    
    with tab2:
        data_preparation(df)
    
    with tab3:
        model_training(df)
    
    with tab4:
        model_evaluation()
    
    with tab5:
        make_predictions()

def model_selection(df):
    st.markdown("## 🎯 Intelligent Model Selection")
    
    # Analyze data characteristics
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Data Overview")
        st.write(f"**Rows**: {len(df):,}")
        st.write(f"**Numeric Features**: {len(numeric_cols)}")
        st.write(f"**Categorical Features**: {len(categorical_cols)}")
        st.write(f"**Missing Values**: {df.isnull().sum().sum()}")
    
    with col2:
        st.markdown("### 🎯 Target Variable")
        target_column = st.selectbox(
            "Select target variable for prediction",
            df.columns,
            help="Choose the column you want to predict"
        )
    
    if target_column:
        # Determine problem type
        problem_type = determine_problem_type(df, target_column)
        
        st.markdown("### 🤖 AI Model Recommendations")
        
        # Display problem type
        if problem_type == "classification":
            st.success("🎯 **Classification Problem Detected**")
            unique_values = df[target_column].nunique()
            if unique_values == 2:
                st.info("📊 Binary Classification (2 classes)")
            else:
                st.info(f"📊 Multi-class Classification ({unique_values} classes)")
        else:
            st.success("📈 **Regression Problem Detected**")
            st.info("📊 Continuous target variable")
        
        # Model recommendations
        recommendations = get_model_recommendations(df, target_column, problem_type)
        
        st.markdown("### 💡 Recommended Models")
        
        for i, (model_name, description, pros, cons) in enumerate(recommendations):
            with st.expander(f"🏆 {i+1}. {model_name}"):
                st.write(f"**Description**: {description}")
                st.write(f"**Pros**: {pros}")
                st.write(f"**Cons**: {cons}")
                
                if st.button(f"Select {model_name}", key=f"select_{model_name}"):
                    st.session_state.selected_model = model_name
                    st.session_state.target_column = target_column
                    st.session_state.problem_type = problem_type
                    st.success(f"✅ Selected {model_name} for {problem_type}")
        
        # Store selections in session state
        if 'selected_model' not in st.session_state:
            st.session_state.selected_model = recommendations[0][0]  # Default to first recommendation
            st.session_state.target_column = target_column
            st.session_state.problem_type = problem_type

def data_preparation(df):
    st.markdown("## ⚙️ Data Preparation")
    
    if 'target_column' not in st.session_state:
        st.warning("⚠️ Please select a target variable in the Model Selection tab first.")
        return
    
    target_column = st.session_state.target_column
    
    # Feature selection
    st.markdown("### 🔧 Feature Selection")
    
    available_features = [col for col in df.columns if col != target_column]
    selected_features = st.multiselect(
        "Select features for training",
        available_features,
        default=available_features[:10] if len(available_features) > 10 else available_features
    )
    
    if not selected_features:
        st.warning("Please select at least one feature.")
        return
    
    # Data preprocessing options
    st.markdown("### 🧹 Data Preprocessing")
    
    col1, col2 = st.columns(2)
    
    with col1:
        handle_missing = st.selectbox(
            "Handle missing values",
            ["Drop rows with missing values", "Fill with mean/mode", "Fill with median", "Forward fill"]
        )
        
        scale_features = st.checkbox("Scale numerical features", value=True)
    
    with col2:
        encode_categorical = st.checkbox("Encode categorical variables", value=True)
        
        remove_outliers = st.checkbox("Remove outliers (IQR method)")
    
    # Preview preprocessed data
    if st.button("🔍 Preview Preprocessed Data"):
        processed_df = preprocess_data(
            df, target_column, selected_features,
            handle_missing, scale_features, encode_categorical, remove_outliers
        )
        
        if processed_df is not None:
            st.success("✅ Data preprocessing completed!")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Original Rows", len(df))
            with col2:
                st.metric("Processed Rows", len(processed_df))
            with col3:
                st.metric("Features", len(selected_features))
            
            st.dataframe(processed_df.head(), use_container_width=True)
            
            # Store processed data
            st.session_state.processed_data = processed_df
            st.session_state.selected_features = selected_features
            st.session_state.preprocessing_config = {
                'handle_missing': handle_missing,
                'scale_features': scale_features,
                'encode_categorical': encode_categorical,
                'remove_outliers': remove_outliers
            }

def model_training(df):
    st.markdown("## 🚀 Model Training")
    
    if 'processed_data' not in st.session_state:
        st.warning("⚠️ Please prepare your data in the Data Preparation tab first.")
        return
    
    processed_df = st.session_state.processed_data
    target_column = st.session_state.target_column
    selected_model = st.session_state.selected_model
    problem_type = st.session_state.problem_type
    
    # Training configuration
    st.markdown("### ⚙️ Training Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        test_size = st.slider("Test set size", 0.1, 0.4, 0.2)
    with col2:
        random_state = st.number_input("Random state", value=42)
    with col3:
        cv_folds = st.number_input("Cross-validation folds", 3, 10, 5)
    
    # Model hyperparameters
    st.markdown("### 🎛️ Model Hyperparameters")
    
    hyperparameters = configure_hyperparameters(selected_model, problem_type)
    
    # Train model
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("🔄 Training model... This may take a moment."):
            try:
                # Prepare data for training
                X = processed_df.drop(columns=[target_column])
                y = processed_df[target_column]
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
                
                # Initialize and train model
                model = initialize_model(selected_model, problem_type, hyperparameters)
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                metrics = calculate_metrics(y_test, y_pred, problem_type)
                
                # Store results
                st.session_state.trained_model = model
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.y_pred = y_pred
                st.session_state.training_metrics = metrics
                st.session_state.feature_names = X.columns.tolist()
                
                st.success("✅ Model training completed successfully!")
                
                # Display quick results
                st.markdown("### 📊 Quick Results")
                
                if problem_type == "classification":
                    accuracy = metrics['accuracy']
                    st.metric("🎯 Accuracy", f"{accuracy:.3f}")
                else:
                    r2 = metrics['r2_score']
                    rmse = metrics['rmse']
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("📈 R² Score", f"{r2:.3f}")
                    with col2:
                        st.metric("📉 RMSE", f"{rmse:.3f}")
                
                # Feature importance (if available)
                if hasattr(model, 'feature_importances_'):
                    st.markdown("### 🎯 Feature Importance")
                    
                    importance_df = pd.DataFrame({
                        'feature': X.columns,
                        'importance': model.feature_importances_
                    }).sort_values('importance', ascending=False)
                    
                    fig = px.bar(
                        importance_df.head(10),
                        x='importance',
                        y='feature',
                        orientation='h',
                        title="Top 10 Most Important Features"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")

def model_evaluation():
    st.markdown("## 📊 Model Evaluation")
    
    if 'trained_model' not in st.session_state:
        st.warning("⚠️ Please train a model first in the Model Training tab.")
        return
    
    metrics = st.session_state.training_metrics
    problem_type = st.session_state.problem_type
    y_test = st.session_state.y_test
    y_pred = st.session_state.y_pred
    
    # Detailed metrics
    st.markdown("### 📈 Performance Metrics")
    
    if problem_type == "classification":
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("🎯 Accuracy", f"{metrics['accuracy']:.3f}")
        with col2:
            st.metric("🎯 Precision", f"{metrics['precision']:.3f}")
        with col3:
            st.metric("🎯 Recall", f"{metrics['recall']:.3f}")
        
        # Classification report
        st.markdown("### 📋 Detailed Classification Report")
        report_df = pd.DataFrame(metrics['classification_report']).transpose()
        st.dataframe(report_df.round(3), use_container_width=True)
        
        # Confusion matrix
        st.markdown("### 🔥 Confusion Matrix")
        
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)
        
        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title="Confusion Matrix"
        )
        st.plotly_chart(fig, use_container_width=True)
        
    else:  # Regression
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("📈 R² Score", f"{metrics['r2_score']:.3f}")
        with col2:
            st.metric("📉 RMSE", f"{metrics['rmse']:.3f}")
        with col3:
            st.metric("📊 MAE", f"{metrics['mae']:.3f}")
        
        # Residual plot
        st.markdown("### 📊 Residual Analysis")
        
        residuals = y_test - y_pred
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Residuals vs predicted
            fig = px.scatter(
                x=y_pred,
                y=residuals,
                title="Residuals vs Predicted Values"
            )
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Actual vs predicted
            fig = px.scatter(
                x=y_test,
                y=y_pred,
                title="Actual vs Predicted Values"
            )
            fig.add_line(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()], line_color="red")
            st.plotly_chart(fig, use_container_width=True)
    
    # Model interpretability
    if hasattr(st.session_state.trained_model, 'feature_importances_'):
        st.markdown("### 🧠 Model Interpretability")
        
        feature_importance = pd.DataFrame({
            'feature': st.session_state.feature_names,
            'importance': st.session_state.trained_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Feature importance plot
        fig = px.bar(
            feature_importance.head(15),
            x='importance',
            y='feature',
            orientation='h',
            title="Feature Importance Rankings"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance table
        st.dataframe(feature_importance, use_container_width=True)
    
    # Model export
    st.markdown("### 💾 Model Export")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📁 Save Model"):
            model_filename = f"trained_model_{st.session_state.selected_model.lower().replace(' ', '_')}.pkl"
            joblib.dump(st.session_state.trained_model, model_filename)
            st.success(f"✅ Model saved as {model_filename}")
    
    with col2:
        if st.button("📊 Export Results"):
            results = {
                'model': st.session_state.selected_model,
                'problem_type': problem_type,
                'metrics': metrics,
                'features': st.session_state.feature_names
            }
            
            results_df = pd.DataFrame([results])
            csv = results_df.to_csv(index=False)
            
            st.download_button(
                label="📥 Download Results CSV",
                data=csv,
                file_name="model_results.csv",
                mime="text/csv"
            )

def make_predictions():
    st.markdown("## 🔮 Make Predictions")
    
    if 'trained_model' not in st.session_state:
        st.warning("⚠️ Please train a model first in the Model Training tab.")
        return
    
    model = st.session_state.trained_model
    feature_names = st.session_state.feature_names
    problem_type = st.session_state.problem_type
    
    st.info("Enter feature values to make predictions with your trained model")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        ["🖊️ Manual Input", "📁 Upload CSV", "🎲 Random Sample"],
        horizontal=True
    )
    
    if input_method == "🖊️ Manual Input":
        manual_prediction_input(model, feature_names, problem_type)
    elif input_method == "📁 Upload CSV":
        csv_prediction_input(model, feature_names, problem_type)
    else:
        random_sample_prediction(model, feature_names, problem_type)

def manual_prediction_input(model, feature_names, problem_type):
    """Manual input for predictions"""
    st.markdown("### 🖊️ Manual Feature Input")
    
    # Create input fields for each feature
    input_values = {}
    
    # Organize inputs in columns
    num_cols = 3
    cols = st.columns(num_cols)
    
    for i, feature in enumerate(feature_names):
        col = cols[i % num_cols]
        
        with col:
            # Determine input type based on feature name and data
            if 'date' in feature.lower():
                input_values[feature] = st.date_input(f"📅 {feature}")
            elif any(word in feature.lower() for word in ['id', 'count', 'number', 'qty']):
                input_values[feature] = st.number_input(f"🔢 {feature}", value=0)
            else:
                input_values[feature] = st.number_input(f"📊 {feature}", value=0.0)
    
    # Make prediction
    if st.button("🔮 Make Prediction", type="primary"):
        try:
            # Prepare input data
            input_df = pd.DataFrame([input_values])
            
            # Make prediction
            prediction = model.predict(input_df)
            
            # Display result
            st.markdown("### 🎯 Prediction Result")
            
            if problem_type == "classification":
                st.success(f"**Predicted Class**: {prediction[0]}")
                
                # Prediction probability if available
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(input_df)[0]
                    classes = model.classes_
                    
                    prob_df = pd.DataFrame({
                        'Class': classes,
                        'Probability': probabilities
                    }).sort_values('Probability', ascending=False)
                    
                    st.markdown("#### 📊 Class Probabilities")
                    
                    fig = px.bar(
                        prob_df,
                        x='Class',
                        y='Probability',
                        title="Prediction Probabilities"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.dataframe(prob_df, use_container_width=True)
            else:
                st.success(f"**Predicted Value**: {prediction[0]:.3f}")
                
        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")

def csv_prediction_input(model, feature_names, problem_type):
    """CSV upload for batch predictions"""
    st.markdown("### 📁 Batch Predictions from CSV")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file with feature data",
        type=['csv'],
        help="CSV should contain columns matching the trained features"
    )
    
    if uploaded_file is not None:
        try:
            pred_df = pd.read_csv(uploaded_file)
            
            # Check if required features are present
            missing_features = set(feature_names) - set(pred_df.columns)
            if missing_features:
                st.error(f"❌ Missing required features: {', '.join(missing_features)}")
                return
            
            # Select only required features
            pred_df = pred_df[feature_names]
            
            st.write("### 👀 Data Preview")
            st.dataframe(pred_df.head(), use_container_width=True)
            
            if st.button("🔮 Generate Predictions"):
                with st.spinner("🔄 Making predictions..."):
                    predictions = model.predict(pred_df)
                    
                    # Add predictions to dataframe
                    result_df = pred_df.copy()
                    result_df['Prediction'] = predictions
                    
                    if problem_type == "classification" and hasattr(model, 'predict_proba'):
                        probabilities = model.predict_proba(pred_df)
                        for i, class_name in enumerate(model.classes_):
                            result_df[f'Prob_{class_name}'] = probabilities[:, i]
                    
                    st.success(f"✅ Generated {len(predictions)} predictions!")
                    
                    # Display results
                    st.markdown("### 📊 Prediction Results")
                    st.dataframe(result_df, use_container_width=True)
                    
                    # Download results
                    csv = result_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
                    
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

def random_sample_prediction(model, feature_names, problem_type):
    """Generate predictions for random samples"""
    st.markdown("### 🎲 Random Sample Predictions")
    
    num_samples = st.number_input("Number of random samples", 1, 100, 5)
    
    if st.button("🎲 Generate Random Predictions"):
        try:
            # Generate random data (simplified approach)
            np.random.seed(42)
            
            random_data = {}
            for feature in feature_names:
                # Generate random values (this is simplified - in reality you'd want more sophisticated generation)
                random_data[feature] = np.random.normal(0, 1, num_samples)
            
            random_df = pd.DataFrame(random_data)
            
            # Make predictions
            predictions = model.predict(random_df)
            
            # Display results
            result_df = random_df.copy()
            result_df['Prediction'] = predictions
            
            st.markdown("### 📊 Random Sample Predictions")
            st.dataframe(result_df, use_container_width=True)
            
            # Prediction distribution
            if problem_type == "classification":
                pred_counts = pd.Series(predictions).value_counts()
                fig = px.pie(
                    values=pred_counts.values,
                    names=pred_counts.index,
                    title="Prediction Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                fig = px.histogram(
                    x=predictions,
                    title="Prediction Distribution",
                    nbins=20
                )
                st.plotly_chart(fig, use_container_width=True)
                
        except Exception as e:
            st.error(f"❌ Error generating predictions: {str(e)}")

# Helper functions

def determine_problem_type(df, target_column):
    """Determine if it's a classification or regression problem"""
    if df[target_column].dtype in ['object', 'category']:
        return "classification"
    elif df[target_column].nunique() <= 10:
        return "classification"
    else:
        return "regression"

def get_model_recommendations(df, target_column, problem_type):
    """Get model recommendations based on data characteristics"""
    n_samples = len(df)
    n_features = len(df.columns) - 1
    
    if problem_type == "classification":
        recommendations = [
            ("Random Forest", 
             "Ensemble method that combines multiple decision trees",
             "Handles mixed data types, feature importance, robust to overfitting",
             "Can be slow on large datasets, less interpretable"),
            
            ("Logistic Regression",
             "Linear model for classification with probability estimates",
             "Fast, interpretable, works well with linear relationships",
             "Assumes linear relationships, sensitive to outliers"),
            
            ("Support Vector Machine",
             "Finds optimal decision boundary between classes",
             "Effective in high dimensions, memory efficient",
             "Slow on large datasets, requires feature scaling")
        ]
    else:
        recommendations = [
            ("Random Forest",
             "Ensemble method that averages multiple decision trees",
             "Handles non-linear relationships, robust to outliers",
             "Can overfit with very noisy data, less interpretable"),
            
            ("Linear Regression",
             "Linear relationship between features and target",
             "Fast, interpretable, works well with linear data",
             "Assumes linear relationships, sensitive to outliers"),
            
            ("Support Vector Regression",
             "Extension of SVM for regression problems",
             "Effective in high dimensions, robust to outliers",
             "Slow on large datasets, requires parameter tuning")
        ]
    
    return recommendations

def configure_hyperparameters(model_name, problem_type):
    """Configure hyperparameters for the selected model"""
    hyperparameters = {}
    
    if "Random Forest" in model_name:
        col1, col2 = st.columns(2)
        with col1:
            hyperparameters['n_estimators'] = st.slider("Number of trees", 10, 200, 100)
            hyperparameters['max_depth'] = st.slider("Max depth", 3, 20, 10)
        with col2:
            hyperparameters['min_samples_split'] = st.slider("Min samples split", 2, 20, 2)
            hyperparameters['min_samples_leaf'] = st.slider("Min samples leaf", 1, 10, 1)
    
    elif "Logistic Regression" in model_name or "Linear Regression" in model_name:
        if problem_type == "classification":
            hyperparameters['C'] = st.slider("Regularization (C)", 0.01, 10.0, 1.0)
            hyperparameters['max_iter'] = st.slider("Max iterations", 100, 1000, 100)
    
    elif "Support Vector" in model_name:
        col1, col2 = st.columns(2)
        with col1:
            hyperparameters['C'] = st.slider("Regularization (C)", 0.1, 10.0, 1.0)
        with col2:
            if problem_type == "classification":
                hyperparameters['kernel'] = st.selectbox("Kernel", ['rbf', 'linear', 'poly'])
            else:
                hyperparameters['kernel'] = st.selectbox("Kernel", ['rbf', 'linear', 'poly'])
    
    return hyperparameters

def initialize_model(model_name, problem_type, hyperparameters):
    """Initialize the selected model with hyperparameters"""
    if "Random Forest" in model_name:
        if problem_type == "classification":
            return RandomForestClassifier(**hyperparameters, random_state=42)
        else:
            return RandomForestRegressor(**hyperparameters, random_state=42)
    
    elif "Logistic Regression" in model_name:
        return LogisticRegression(**hyperparameters, random_state=42)
    
    elif "Linear Regression" in model_name:
        return LinearRegression()
    
    elif "Support Vector" in model_name:
        if problem_type == "classification":
            return SVC(**hyperparameters, random_state=42, probability=True)
        else:
            return SVR(**hyperparameters)

def calculate_metrics(y_true, y_pred, problem_type):
    """Calculate appropriate metrics based on problem type"""
    metrics = {}
    
    if problem_type == "classification":
        from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
        metrics['classification_report'] = classification_report(y_true, y_pred, output_dict=True)
    
    else:  # regression
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2_score'] = r2_score(y_true, y_pred)
    
    return metrics

def preprocess_data(df, target_column, selected_features, handle_missing, scale_features, encode_categorical, remove_outliers):
    """Preprocess data based on selected options"""
    # Create a copy of the dataframe
    processed_df = df.copy()
    
    # Select only target and selected features
    columns_to_keep = [target_column] + selected_features
    processed_df = processed_df[columns_to_keep]
    
    # Handle missing values
    if handle_missing == "Drop rows with missing values":
        processed_df = processed_df.dropna()
    elif handle_missing == "Fill with mean/mode":
        for col in processed_df.columns:
            if processed_df[col].dtype in ['object', 'category']:
                processed_df[col].fillna(processed_df[col].mode()[0], inplace=True)
            else:
                processed_df[col].fillna(processed_df[col].mean(), inplace=True)
    elif handle_missing == "Fill with median":
        for col in processed_df.columns:
            if processed_df[col].dtype in ['object', 'category']:
                processed_df[col].fillna(processed_df[col].mode()[0], inplace=True)
            else:
                processed_df[col].fillna(processed_df[col].median(), inplace=True)
    elif handle_missing == "Forward fill":
        processed_df.fillna(method='ffill', inplace=True)
    
    # Encode categorical variables
    if encode_categorical:
        categorical_cols = processed_df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != target_column]
        
        for col in categorical_cols:
            le = LabelEncoder()
            processed_df[col] = le.fit_transform(processed_df[col].astype(str))
    
    # Remove outliers
    if remove_outliers:
        numeric_cols = processed_df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != target_column]
        
        for col in numeric_cols:
            Q1 = processed_df[col].quantile(0.25)
            Q3 = processed_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            processed_df = processed_df[
                (processed_df[col] >= lower_bound) & 
                (processed_df[col] <= upper_bound)
            ]
    
    # Scale features
    if scale_features:
        numeric_cols = processed_df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != target_column]
        
        scaler = StandardScaler()
        processed_df[numeric_cols] = scaler.fit_transform(processed_df[numeric_cols])
    
    return processed_df

if __name__ == "__main__":
    main()
