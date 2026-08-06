import streamlit as st
import pandas as pd
import joblib
import json
from datetime import datetime

# Load the trained model
model = joblib.load('best_house_price_model.joblib')

# Load preprocessing info
with open('preprocessing_info.json', 'r') as f:
    preprocessing_info = json.load(f)

model_features = preprocessing_info['model_features']
unique_cities = preprocessing_info['unique_cities']
unique_statezips = preprocessing_info['unique_statezips']

st.title('House Price Prediction App')
st.write('Enter the details of the house to get a price prediction.')

# --- Input Features --- 

st.header('House Details')

# Numerical Inputs
bedrooms = st.slider('Number of Bedrooms', 0.0, 10.0, 3.0, 0.5)
bathrooms = st.slider('Number of Bathrooms', 0.0, 8.0, 2.0, 0.25)
sqft_living = st.number_input('Square Footage of Living Area', 100, 10000, 1500)
sqft_lot = st.number_input('Square Footage of Lot Area', 100, 200000, 5000)
floors = st.slider('Number of Floors', 1.0, 4.0, 1.0, 0.5)
waterfront = st.selectbox('Waterfront Property', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
view = st.slider('View Quality (0-4)', 0, 4, 0)
condition = st.slider('Condition (1-5)', 1, 5, 3)
sqft_above = st.number_input('Square Footage Above Ground', 100, 10000, 1500)
sqft_basement = st.number_input('Square Footage of Basement', 0, 5000, 0)
yr_built = st.number_input('Year Built', 1900, datetime.now().year, 2000)
yr_renovated = st.number_input('Year Renovated (0 if not renovated)', 0, datetime.now().year, 0)

# Date Input
prediction_date = st.date_input('Prediction Date', datetime.now().date())

# Categorical Inputs
city = st.selectbox('City', sorted(unique_cities))
statezip = st.selectbox('Statezip', sorted(unique_statezips))

# --- Preprocessing Function --- 

def preprocess_input(bedrooms, bathrooms, sqft_living, sqft_lot, floors,
                     waterfront, view, condition, sqft_above, sqft_basement,
                     yr_built, yr_renovated, prediction_date, city, statezip,
                     model_features, unique_cities, unique_statezips):
    
    # Create a dictionary from inputs
    input_data = {
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sqft_living': sqft_living,
        'sqft_lot': sqft_lot,
        'floors': floors,
        'waterfront': waterfront,
        'view': view,
        'condition': condition,
        'sqft_above': sqft_above,
        'sqft_basement': sqft_basement,
        'yr_built': yr_built,
        'yr_renovated': yr_renovated,
        'city': city,
        'statezip': statezip
    }
    
    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Extract time-based features from prediction_date
    input_df['year'] = prediction_date.year
    input_df['month'] = prediction_date.month
    input_df['day'] = prediction_date.day
    input_df['dayofweek'] = prediction_date.weekday() # Monday=0, Sunday=6
    input_df['dayofyear'] = prediction_date.timetuple().tm_yday
    
    # One-hot encode city and statezip, ensuring all possible columns are present
    # (even if not in current input)
    
    # Create dummy columns for all unique cities and statezips found during training
    for c in unique_cities:
        if f'city_{c}' not in input_df.columns:
            input_df[f'city_{c}'] = 0
    for sz in unique_statezips:
        if f'statezip_{sz}' not in input_df.columns:
            input_df[f'statezip_{sz}'] = 0

    # Set the value for the selected city and statezip
    if f'city_{city}' in input_df.columns:
        input_df[f'city_{city}'] = 1
    if f'statezip_{statezip}' in input_df.columns:
        input_df[f'statezip_{statezip}'] = 1

    # Drop the original 'city' and 'statezip' columns after encoding
    input_df = input_df.drop(columns=['city', 'statezip'])

    # Ensure the order of columns matches the training data
    # Also handle 'drop_first=True' by removing the first alphabetically sorted column if it exists
    final_input_df = pd.DataFrame(0, index=[0], columns=model_features)
    for col in input_df.columns:
        if col in final_input_df.columns:
            final_input_df[col] = input_df[col].iloc[0]

    return final_input_df

# --- Prediction --- 

if st.button('Predict Price'):
    processed_input = preprocess_input(
        bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
        view, condition, sqft_above, sqft_basement, yr_built, yr_renovated,
        prediction_date, city, statezip, model_features, unique_cities, unique_statezips
    )
    
    prediction = model.predict(processed_input)[0]
    st.success(f'Predicted House Price: ${prediction:,.2f}')
