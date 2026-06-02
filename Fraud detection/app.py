import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Credit Card Fraud Detector", layout="wide")

@st.cache_resource
def load_assets():
    try:
        model = joblib.load("best_fraud_model.pkl")
        scaler = joblib.load("fraud_scaler.pkl")
        return model, scaler
    except FileNotFoundError:
        st.error(
            "Configuration Error: Could not find 'best_fraud_model.pkl' or 'fraud_scaler.pkl' "
            "in the execution directory. Ensure these files are placed in the same folder as app.py."
        )
        return None, None

model, scaler = load_assets()

st.title("Credit Card Fraud Detection Dashboard")
st.write(
    "This analytical dashboard utilizes a machine learning classifier to evaluate "
    "transaction parameters and identify anomalous, high-risk fraudulent behavior."
)

if model and scaler:
    expected_features = scaler.feature_names_in_
    
    tab1, tab2 = st.tabs(["Batch File Processor", "Single Transaction Tester"])

    with tab1:
        st.header("Batch Transaction Evaluation")
        st.write("Upload a dataset in CSV format to process multiple transactions simultaneously.")
        
        uploaded_file = st.file_uploader("Upload transaction source file (CSV)", type=["csv"])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.subheader("Raw Data Preview")
            st.dataframe(df.head(10))
            
            target_col = 'is_fraud' if 'is_fraud' in df.columns else 'Class'
            df_features = df.drop(columns=[target_col], errors='ignore')
            
            df_numerical = df_features.select_dtypes(include=[np.number])
            
            missing_cols = [col for col in expected_features if col not in df_numerical.columns]
            
            if missing_cols:
                st.error(f"Validation Error: The uploaded file is missing mandatory columns: {missing_cols}")
            else:
                df_subset = df_numerical[expected_features]
                
                clean_mask = ~df_subset.isna().any(axis=1)
                df_subset = df_subset[clean_mask]
                df_display = df[clean_mask].copy()
                
                if st.button("Execute Fraud Diagnostics"):
                    with st.spinner("Processing transaction telemetry..."):
                        scaled_batch = scaler.transform(df_subset)
                        
                        predictions = model.predict(scaled_batch)
                        probabilities = model.predict_proba(scaled_batch)[:, 1]
                        
                        df_display['Fraud Risk %'] = (probabilities * 100).round(2)
                        df_display['Status'] = ["Fraud" if p == 1 else "Legitimate" for p in predictions]
                        
                        ordered_cols = ['Status', 'Fraud Risk %'] + [c for c in df_display.columns if c not in ['Status', 'Fraud Risk %']]
                        df_display = df_display[ordered_cols]
                        
                        st.success("Analysis Execution Successful")
                        st.subheader("Flagged Anomalies Dashboard")
                        
                        fraudulent_rows = df_display[df_display['Status'] == "Fraud"]
                        legitimate_rows = df_display[df_display['Status'] == "Legitimate"]
                        
                        st.info(
                            f"Metrics Summary | Total Records Processed: {len(df_display):,} | "
                            f"Total Fraud Anomalies Flagged: {len(fraudulent_rows):,}"
                        )
                        
                        if not fraudulent_rows.empty:
                            st.write("### Flagged Fraudulent Transactions")
                            st.dataframe(fraudulent_rows)
                        else:
                            st.write("### Flagged Fraudulent Transactions")
                            st.info("No records matched operational risk profiles.")
                        
                        st.write("### Legitimate Transactions Preview (Sample Limit: Top 100 Rows)")
                        st.dataframe(legitimate_rows.head(100))
                        
                        csv_output = df_display.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Export Full Diagnostic Report",
                            data=csv_output,
                            file_name="fraud_diagnostics_report.csv",
                            mime="text/csv"
                        )

    with tab2:
        st.header("Manual Transaction Evaluation")
        st.write("Populate input parameters below to verify an individual transaction sequence.")
        
        user_inputs = {}
        columns_layout = st.columns(3)
        
        for idx, feature in enumerate(expected_features):
            with columns_layout[idx % 3]:
                if feature.lower() == 'amount':
                    user_inputs[feature] = st.number_input(f"{feature}", min_value=0.0, max_value=100000.0, value=100.0)
                else:
                    user_inputs[feature] = st.number_input(f"{feature}", value=0.0)
                    
        if st.button("Evaluate Transaction Profile"):
            single_row_df = pd.DataFrame([user_inputs])[expected_features]
            
            scaled_single = scaler.transform(single_row_df)
            single_pred = model.predict(scaled_single)[0]
            single_proba = model.predict_proba(scaled_single)[0][1]
            
            st.markdown("---")
            st.subheader("Diagnostic Results")
            if single_pred == 1:
                st.error(f"High Fraud Risk Detected (Confidence Level: {single_proba * 100:.2f}%)")
            else:
                st.success(f"Legitimate Transaction Profile Verified (Fraud Probability Score: {single_proba * 100:.2f}%)")