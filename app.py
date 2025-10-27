import streamlit as st
import pickle
import pandas as pd
import numpy as np

# --- 1. LOAD MODELS ---
# Load the saved Naive Bayes model
try:
    model = pickle.load(open("E-Coli_model.pickle", 'rb'))
except FileNotFoundError:
    st.error("Error: 'E-Coli_model.pickle' not found. Please make sure it's in the same directory.")
    st.stop()

# Load the saved OneHotEncoder
try:
    encoder = pickle.load(open("EColi-encoder.pickle", 'rb'))
except FileNotFoundError:
    st.error("Error: 'EColi-encoder.pickle' not found. Please make sure it's in the same directory.")
    st.stop()

# --- 2. DEFINE PREDICTION FUNCTION ---
# This function replicates the preprocessing from your notebook
def predict_promoter(sequence):
    # 1. Basic validation
    if not sequence:
        return None, "Please enter a DNA sequence."
        
    # Remove any spaces or newlines
    cleaned_sequence = "".join(sequence.split())
    
    # Check length (your model was trained on 57-char sequences)
    if len(cleaned_sequence) != 57:
        st.warning(f"Warning: Your model was trained on sequences of length 57. Your sequence is {len(cleaned_sequence)}.")
        # We can still try, but the encoder might handle it
        # depending on 'handle_unknown'
    
    # Convert string to list of characters
    genome_list = list(cleaned_sequence)
    
    # Put it into a 2D array-like structure (a DataFrame) for the encoder
    df_test = pd.DataFrame([genome_list])
    
    # 3. Transform using the loaded encoder [cite: 781]
    try:
        data_test = encoder.transform(df_test)
    except Exception as e:
        return None, f"Error during data encoding: {e}"

    # 4. Predict using the loaded model [cite: 782]
    try:
        prediction = model.predict(data_test)
        probability = model.predict_proba(data_test)
        
        # Get the probability of the predicted class
        prob_percent = probability[0][prediction[0]] * 100
        
        return prediction[0], prob_percent
        
    except Exception as e:
        return None, f"Error during prediction: {e}"

# --- 3. BUILD THE USER INTERFACE (UI) ---

# Set the page title and icon
st.set_page_config(page_title="E. coli Promoter Detector", page_icon="🧬")

# Title and description
st.title("🧬 E. coli Promoter Sequence Detector")
st.write(
    "Enter a 57-character DNA sequence to predict if it is a "
    "**Promoter (+)** or **Non-Promoter (-)**."
)

# Text area for user input
sequence_input = st.text_area(
    "Enter DNA Sequence:",
    "ttactagcaatacgcttgcgttcggtggttaagtatgtataatgcgcgggcttgtcg",
    height=100
)

# "Predict" button
if st.button("Classify Sequence"):
    
    # Call the prediction function
    prediction, result = predict_promoter(sequence_input)
    
    if prediction is not None:
        # Display the result
        if prediction == 1:
            st.success(f"**Result: PROMOTER (+)**")
            st.metric(label="Model Confidence", value=f"{result:.2f}%")
        else:
            st.error(f"**Result: NON-PROMOTER (-)**")
            st.metric(label="Model Confidence", value=f"{result:.2f}%")
    else:
        # Show an error if something went wrong
        st.error(result)