import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(

    page_title='House Price Prediction',

    page_icon='🏠',

    layout='wide'
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

h1 {
    color: #1f4e79;
    text-align: center;
    font-weight: bold;
}

.stButton>button {
    background-color: #1f77b4;
    color: white;
    font-size: 20px;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    border: none;
}

.stButton>button:hover {
    background-color: #0d4f8b;
    color: white;
}

.prediction-box {
    padding: 25px;
    border-radius: 15px;
    background-color: #d4edda;
    color: #155724;
    font-size: 30px;
    font-weight: bold;
    text-align: center;
    margin-top: 25px;
}

.info-box {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL & SCALER
# =========================

model = joblib.load('house_price_model.pkl')

scaler = joblib.load('scaler.pkl')

# =========================
# IMAGE
# =========================

st.image(
    'https://pythongeeks.org/wp-content/uploads/2024/04/predicting-house-prices-scaled.webp',
    use_container_width=True
)

# =========================
# TITLE
# =========================

st.title('🏠 House Price Prediction App')

st.markdown("""
<div class="info-box">

### Predict House Prices Using Machine Learning

Enter property details below.

</div>
""", unsafe_allow_html=True)

# =========================
# INPUT SECTION
# =========================

col1, col2 = st.columns(2)

with col1:

    Size_in_SqFt = st.number_input(

        '📐 Size in SqFt',

        min_value=100,

        value=1200
    )

    BHK = st.number_input(

        '🛏️ Number of BHK',

        min_value=1,

        value=2
    )

    Age_of_Property = st.number_input(

        '🏚️ Age of Property',

        min_value=0,

        value=5
    )

    Nearby_Schools = st.number_input(

        '🏫 Nearby Schools',

        min_value=0,

        value=2
    )

with col2:

    Price_per_SqFt = st.number_input(

        '💰 Price per SqFt',

        min_value=1000,

        value=5000
    )

    Nearby_Hospitals = st.number_input(

        '🏥 Nearby Hospitals',

        min_value=0,

        value=1
    )

    Total_Floors = st.number_input(

        '🏢 Total Floors',

        min_value=1,

        value=5
    )

# =========================
# PREDICTION
# =========================

if st.button('🔍 Predict House Price'):

    input_data = pd.DataFrame([[

        Size_in_SqFt,

        Price_per_SqFt,

        BHK,

        Age_of_Property,

        Nearby_Schools,

        Nearby_Hospitals,

        Total_Floors

    ]], columns=[

        'Size_in_SqFt',

        'Price_per_SqFt',

        'BHK',

        'Age_of_Property',

        'Nearby_Schools',

        'Nearby_Hospitals',

        'Total_Floors'
    ])

    # Scale Input

    input_scaled = scaler.transform(input_data)

    # Prediction

    prediction = model.predict(input_scaled)

    # Display Result

    st.markdown(

        f"""
        <div class="prediction-box">
            Estimated House Price <br><br>
            ₹ {prediction[0]:,.2f} Lakhs
        </div>
        """,

        unsafe_allow_html=True
    )

# =========================
# FOOTER
# =========================

st.markdown("""
---
### ✅ Best Model Used
Random Forest Regressor
""")