# Business Popularity Prediction App

A Streamlit web application that predicts whether a business will be popular (rating >= 4) based on various business characteristics using a trained HistGradientBoostingClassifier model.

## Features

- **Interactive Input Interface**: Easy-to-use form with sliders, dropdowns, and checkboxes
- **Real-time Predictions**: Instant predictions with probability scores
- **Minimalist Design**: Clean, professional UI with blue accents and red highlights
- **Responsive Layout**: Two-column layout with inputs on the left and results on the right

## Input Parameters

- **Review Count**: Number of reviews (0-1000)
- **Price Level**: $, $$, $$$, or $$$$
- **Service Options**: Delivery, Pickup, Reservations (checkboxes)
- **Business Status**: Open/Closed (checkbox)
- **Main Category**: Top 10 business categories
- **City**: Major US cities (New York, Los Angeles, San Francisco, Chicago, Houston)

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the trained model file `hgb_final.pkl` in the same directory as the app.

3. Run the Streamlit app:
```bash
streamlit run app.py
```

## Usage

1. Open your web browser and navigate to the URL shown in the terminal (usually `http://localhost:8501`)
2. Fill in the business characteristics using the input controls on the left
3. Click "🔮 Predict Popularity" to get the prediction
4. View the results on the right side, including:
   - Popularity status (Popular ✅ or Not popular ❌)
   - Success probability percentage
   - Additional insights based on confidence level

## Model Requirements

The app expects a trained `HistGradientBoostingClassifier` model saved as `hgb_final.pkl` using joblib. The model should be trained on the following features:

- Numerical features: review_count, price_num, has_delivery, has_pickup, has_reservation, is_closed, log_review_count, lat_round, lon_round
- Categorical dummy variables: main_category_*, city_requested_*, cat_*

## Design

The app features a minimalist design with:
- White background
- Blue accents (#1f77b4) for primary elements
- Red highlights (#d62728) for important status indicators
- Clean typography and spacing
- Responsive two-column layout

## Troubleshooting

- **Model not found**: Ensure `hgb_final.pkl` is in the same directory as `app.py`
- **Import errors**: Install all requirements using `pip install -r requirements.txt`
- **Prediction errors**: Check that the model was trained with the same feature set as expected by the app
