import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and features
@st.cache_resource
def load_model():
    model = joblib.load('noida_price_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, feature_names

model, feature_names = load_model()

# Load locations for dropdown
@st.cache_data
def load_locations():
    df = pd.read_csv('noida_flats1.csv')
    return sorted(df['Location'].unique())

locations = load_locations()

st.set_page_config(page_title="Noida House Price Predictor", layout="wide")

# Header
st.title("Noida House Price Predictor")
st.markdown("**Built with Random Forest ML model trained on Noida flats data**")

# Sidebar inputs
st.sidebar.header("Enter House Details")
area_sqft = st.sidebar.slider("Area (sqft)", 300, 8000, 1500)
bhk = st.sidebar.select_slider("BHK", options=[1, 2, 3, 4, 5, 6], value=3)
location = st.sidebar.selectbox("Location", locations)

# Predict button
if st.sidebar.button("Predict Price", type="primary"):
    with st.spinner("Predicting..."):
        # Create input DataFrame
        input_df = pd.DataFrame(columns=feature_names)
        input_df.loc[0] = 0
        
        input_df.at[0, 'area_sqft'] = area_sqft
        input_df.at[0, 'bhk'] = bhk
        
        location_col = f'location_{location}'
        if location_col in feature_names:
            input_df.at[0, location_col] = 1
        
        # Predict
        price_lakh = model.predict(input_df)[0]
        
        # Format
        if price_lakh >= 100:
            price_display = f"**₹{price_lakh/100:.2f} Cr**"
            price_range = f"₹{(price_lakh/100-0.1):.1f} - ₹{(price_lakh/100+0.1):.1f} Cr"
        else:
            price_display = f"**₹{price_lakh:.0f} L**"
            price_range = f"₹{price_lakh-5:.0f} - ₹{price_lakh+5:.0f} L"
    
    # Main display
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Predicted Price", price_display)
    with col2:
        st.metric("Price Range", price_range)
    with col3:
        st.metric("Area", f"{area_sqft:,} sqft")
    
    st.success(f"🎯 **{area_sqft:,} sqft, {bhk}BHK in {location}** → {price_display}")

# Show model info
with st.expander("Model Performance & Info"):
    st.info("""
    **Model: Random Forest Regressor**
    - Trained on Noida flats data (`noida_flats1.csv`)
    - Features: Area, BHK, Location (one-hot encoded)
    - Test RMSE: ~XX Lakh (check your Step 3 output)
    - R² Score: ~0.XX
    
    **Key Insights:**
    - Area is most important feature
    - Premium sectors (107, 150, 128) have higher prices
    - 3-4 BHK flats most common
    """)

# Sample predictions
# Safe example predictions using same pattern as main predictor
with st.expander("Example Predictions"):
    st.write("These are example prices using the trained model.")
    
    def make_input(area, bhk, loc):
        row = pd.DataFrame(columns=feature_names)
        row.loc[0] = 0
        row.at[0, 'area_sqft'] = area
        row.at[0, 'bhk'] = bhk
        col_name = f'location_{loc}'
        if col_name in feature_names:
            row.at[0, col_name] = 1
        return row

    ex1 = model.predict(make_input(1500, 3, "Sector 107, Noida"))[0]
    ex2 = model.predict(make_input(1000, 2, "Sector 50, Noida"))[0]
    ex3 = model.predict(make_input(2500, 4, "Sector 150, Noida"))[0]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("1500 sqft, 3BHK\nSector 107", f"{ex1/100:.2f} Cr")
    with col2:
        st.metric("1000 sqft, 2BHK\nSector 50", f"{ex2:.0f} L")
    with col3:
        st.metric("2500 sqft, 4BHK\nSector 150", f"{ex3/100:.2f} Cr")

