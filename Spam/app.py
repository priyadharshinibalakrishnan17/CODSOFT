import os
import joblib
import streamlit as st

# Configuration
MODEL_PATH = 'logistic_spam_model.pkl'
VECTORIZER_PATH = 'tfidf_vectorizer.pkl'

def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        st.error("Error: Model artifacts missing. Ensure pkl files are in the working directory.")
        return None, None
    
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

def main():
    st.set_page_config(page_title="SMS Spam Classifier", layout="centered")
    st.title("SMS Spam Classification Interface")
    st.write("Input text below to evaluate whether the message is legitimate (Ham) or Spam.")
    
    model, vectorizer = load_artifacts()
    
    if model and vectorizer:
        user_input = st.text_area("Message Content", height=150, placeholder="Enter text here...")
        
        if st.button("Evaluate Message", use_container_width=True):
            if user_input.strip():
                # Transformation and Prediction Pipeline
                vectorized_text = vectorizer.transform([user_input])
                prediction = model.predict(vectorized_text)[0]
                
                # Output Presentation
                st.subheader("Classification Result:")
                if str(prediction).lower() in ['spam', '1']:
                    st.error("Identified Status: SPAM")
                else:
                    st.success("Identified Status: LEGITIMATE (HAM)")
            else:
                st.warning("Please provide a valid text input.")

if __name__ == "__main__":
    main()