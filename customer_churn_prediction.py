import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# sklearn imports
from sklearn.model_selection import train_test_split,cross_val_score,StratifiedKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier,VotingClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_curve,auc

# Set page config (must be called before any other Streamlit command)
st.set_page_config(page_title="Telecom Customer Churn Prediction",layout="wide")

# Try importing XGBoost (do not call Streamlit before page config)
try:
    from xgboost import XGBClassifier
    xgboost_available=True
except ImportError:
    xgboost_available=False

st.title("Telecom Customer Churn Prediction(Ensemble Learning)")
if not xgboost_available:
    st.warning("XGBoost is not installed. Using sklearn models only. (pip install xgboost)")

# 1. LOAD DATA
@st.cache_data
def load_data():
    # Ideally load from the uploaded file location or allow upload in app
    # For this script, we assume the file is in the same directory
    try:
        df=pd.read_csv('C:\\Users\\adhan\\Downloads\\Telco-Customer-Churn.csv')
        return df
    except FileNotFoundError:
        return None
    
df=load_data()

if df is None:
    st.error("Please upload dataset in app dictionary")
    st.stop()


# 2. SIDEBAR & NAVIGATION

st.sidebar.header("Navigation")
options = st.sidebar.radio("Go to:",["Model Training & Comparison", "Prediction System"])

# Preprocessing Setup (Global)
# Drop 'Survival Months' to prevent data leakage for prediction
X = df.drop(columns=['Churn'])
y = df['Churn']

# Encode Target
le = LabelEncoder()
y_encoded = le.fit_transform(y) # 0: Alive, 1: Dead (usually)
target_names = le.classes_

# Identify feature types
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()


# Define Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])


# 3. MODEL TRAINING



if options == "Model Training & Comparison":
    st.header("1. Model Training & Comparison")
    
    if st.checkbox("Show Raw Data"):
        st.write(df.head())

    st.subheader("Train Ensemble Models")
    if st.button("Train Models"):
        with st.spinner('Training models... Please wait...'):
            # Split Data
            X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
            
            # Define Models
            models = {
                'Random Forest': RandomForestClassifier(random_state=42),
                'AdaBoost': AdaBoostClassifier(random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(random_state=42)
            }
            if xgboost_available:
                models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

            model_results = []
            trained_models = {}

            # TRAINING LOOP

            for name, model in models.items():
                # Create pipeline
                pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                           ('classifier', model)])
                

                # Cross Validation
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')

                # Fit Final Model
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)
                acc = accuracy_score(y_test, y_pred)


                model_results.append({
                    'Model': name,
                    'CV Accuracy': cv_scores.mean(),
                    'Test Accuracy': acc
                })
                trained_models[name] = pipeline

            
            # Voting Classifier (Ensemble of Ensembles)
            estimators = [(name, model) for name, model in models.items()]
            # Note: Can't easily pipeline VotingClassifier with internal pipelines unless we nest carefully.
            # Simplified approach: VotingClassifier on transformed data OR VotingClassifier of Pipelines
            # Sklearn VotingClassifier accepts pipelines as estimators.
            ensemble = VotingClassifier(estimators=[(name, pipeline) for name, pipeline in trained_models.items()], voting='soft')
            ensemble.fit(X_train, y_train)
            ens_pred = ensemble.predict(X_test)
            ens_acc = accuracy_score(y_test, ens_pred)


            model_results.append({
                'Model': 'Voting Ensemble',
                'CV Accuracy': 0.0, # Skip CV for speed in demo
                'Test Accuracy': ens_acc
            })
            trained_models['Voting Ensemble'] = ensemble


             # Display Results
            results_df = pd.DataFrame(model_results).sort_values(by='Test Accuracy', ascending=False)
            st.write("### Model Performance Metrics")
            # Format only numeric accuracy columns as percentages to avoid formatting errors on string columns
            formatted = results_df.style.format({"CV Accuracy": "{:.2%}", "Test Accuracy": "{:.2%}"})
            st.dataframe(formatted)



            # Visualizations
            st.write("### Visualizations")
            col1, col2 = st.columns(2)


            with col1:
                st.write("**Model Accuracy Comparison**")
                fig, ax = plt.subplots()
                sns.barplot(x='Test Accuracy', y='Model', data=results_df, ax=ax, palette='viridis')
                plt.xlim(0, 1.0)
                st.pyplot(fig)


            with col2:
                st.write("**Confusion Matrix (Best Model)**")
                best_model_name = results_df.iloc[0]['Model']
                best_model = trained_models[best_model_name]
                y_pred_best = best_model.predict(X_test)
                cm = confusion_matrix(y_test, y_pred_best)
                fig2, ax2 = plt.subplots()
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
                plt.ylabel('Actual')
                plt.xlabel('Predicted')
                st.pyplot(fig2)


             # Store best model in session state for downloading/prediction
            st.session_state['best_model'] = best_model
            st.session_state['best_model_name'] = best_model_name
            st.success(f"Training Complete! Best Model: {best_model_name}")


     # Download Section
    if 'best_model' in st.session_state:
        st.write("---")
        st.subheader("Download Model")
        model_to_save = st.session_state['best_model']


        # Save to pickle
        pickle_out = pickle.dumps(model_to_save)
        st.download_button(
            label=f"Download {st.session_state['best_model_name']} as .pkl",
            data=pickle_out,
            file_name='tel_churn_model.pkl',
            mime='application/octet-stream'
        )




# 4. PREDICTION PAGE

elif options == "Prediction System":
    st.header("2. Prediction System")

    # Check if model is trained
    # For a real app, you might load a pre-trained pickle here if it exists.
    # For this dynamic demo, we require training first or load a default if available.
    
    if 'best_model' not in st.session_state:
        st.warning("Please go to the 'Model Training' tab and train the models first!")
    else:
        model = st.session_state['best_model']
        st.subheader("Enter Customer Details")
        
        # Create input form
        user_input = {}
        
        # Split inputs into columns for better layout
        col1, col2 = st.columns(2)
        
        # Generate input fields dynamically
        features = numeric_features + categorical_features
        
        with col1:
            for feature in features[:len(features)//2]:
                if feature in numeric_features:
                    user_input[feature] = st.number_input(feature, value=float(df[feature].mean()))
                else:
                    user_input[feature] = st.selectbox(feature, df[feature].unique())
        
        with col2:
            for feature in features[len(features)//2:]:
                if feature in numeric_features:
                    user_input[feature] = st.number_input(feature, value=float(df[feature].mean()))
                else:
                    user_input[feature] = st.selectbox(feature, df[feature].unique())

        if st.button("Predict Churn Status"):
            # Convert to DataFrame
            input_df = pd.DataFrame([user_input])
            
            # Predict
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0]
            
            result_text = target_names[prediction]
            
            st.write("---")
            if result_text == "Yes":
                st.success(f"**Prediction: {result_text}**")
            else:
                st.error(f"**Prediction: {result_text}**")
            
            st.write(f"**Probability:** Yes: {probability[0]:.2f}, No: {probability[1]:.2f}")

