import streamlit as st
import pandas as pd
import numpy as np
import joblib
from geopy.geocoders import Nominatim

# Load the trained model and preprocessing objects
model = joblib.load('property_price_prediction_model.pkl')
pt = joblib.load('square_ft_transformer.pkl')
encoder = joblib.load('address_encoder.pkl')


st.image(
    "https://images.unsplash.com/photo-1600596542815-ffad4c1539a9",
    caption="Find the estimated value of your dream property",
    use_container_width=True
)


with st.form("property_form"):
    st.title("Property Price Prediction App")

    posted_by = st.selectbox("Posted By", ["Owner", "Dealer", "Builder"])
    if posted_by == "Dealer":
        POSTED_BY_Dealer = 1
        POSTED_BY_Owner = 0
    elif posted_by == "Owner":
        POSTED_BY_Dealer = 0
        POSTED_BY_Owner = 1
    else:
        POSTED_BY_Dealer = 0
        POSTED_BY_Owner = 0

    under_construction = st.selectbox("Under Construction", ["Yes", "No"])

    rera = st.selectbox("RERA", ["Yes", "No"])

    bhk_no = st.number_input("BHK No.(1-20)", min_value=1, max_value=20, value=2)

    bhk_rk = st.selectbox("BHK or RK", ["BHK", "RK"])
    if bhk_rk == "RK":
        BHK_OR_RK_RK = 1
    else:
        BHK_OR_RK_RK = 0

    square_ft = st.number_input(
        "Enter Property Area (Square Feet)",
        min_value=100.0,
        max_value=10000.0,
        value=1200.0,
        step=50.0
    )

    square_ft_transformed = pt.transform(
        pd.DataFrame({'SQUARE_FT': [square_ft]})
    )

    ready_to_move = st.selectbox("Ready to Move", ["Yes", "No"])   

    resale = st.selectbox("Resale", ["Yes", "No"])

    address = st.text_input(
        "Enter Property Address / Locality",
        placeholder="Example: Zirakpur, Chandigarh, India"
    )

    submit = st.form_submit_button("Predict Property Price")

    # Execute when user clicks Submit
    if submit:
        if not address:
            st.error("Please enter a valid address.")
            #return
        
        geolocator = Nominatim(
            user_agent="property_price_prediction_app",
            timeout=10
        )
        
        # Step 1: Geocode the address to get latitude and longitude
        location = geolocator.geocode(address + ", India")
        if location:
            latitude = location.latitude
            longitude = location.longitude
            st.write("latitude:", latitude)
            st.write("longitude:", longitude)
        else:
            st.error("Address not found. Please enter a valid address.")
            latitude = None
            longitude = None
            #return    

        # Transform address
        address_df = pd.DataFrame({
            'ADDRESS': [address]
        })

        address_encoded = encoder.transform(address_df)

        # Step 2: Prepare the input data for prediction
        input_data = pd.DataFrame({
            'UNDER_CONSTRUCTION': [1 if under_construction == "Yes" else 0],
            'RERA': [1 if rera == "Yes" else 0],
            'BHK_NO.': [bhk_no],
            'SQUARE_FT': square_ft_transformed.flatten(),
            'READY_TO_MOVE': [1 if ready_to_move == "Yes" else 0],
            'RESALE': [1 if resale == "Yes" else 0],
            'LONGITUDE': [longitude],
            'LATITUDE': [latitude],
            'POSTED_BY_Dealer': [POSTED_BY_Dealer],
            'POSTED_BY_Owner': [POSTED_BY_Owner],          
            'BHK_OR_RK_RK': [BHK_OR_RK_RK],         
            'ADDRESS_ENCODED': address_encoded.flatten()
        })

        # Step 3: Make the prediction
        predicted_price = model.predict(input_data)[0]

        # Step 4: Display the predicted price
        st.success(f"The predicted property price is: ₹{predicted_price:,.2f} Lakhs")       