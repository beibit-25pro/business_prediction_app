"""
Script to create a sample model for testing the Streamlit app.
This creates a dummy model that can be used for demonstration purposes.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
import joblib

# Create sample data
np.random.seed(42)
n_samples = 1000

# Generate sample features
data = {
    'review_count': np.random.poisson(50, n_samples),
    'price_num': np.random.choice([1, 2, 3, 4], n_samples, p=[0.3, 0.4, 0.2, 0.1]),
    'has_delivery': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
    'has_pickup': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
    'has_reservation': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
    'is_closed': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
    'log_review_count': np.log1p(np.random.poisson(50, n_samples)),
    'lat_round': np.random.uniform(25, 49, n_samples).round(2),
    'lon_round': np.random.uniform(-125, -66, n_samples).round(2),
}

# Add category dummy variables
categories = ['Restaurants', 'Food', 'Bars', 'Coffee & Tea', 'Fast Food',
              'Pizza', 'Sandwiches', 'American (Traditional)', 'Mexican', 'Italian']
for cat in categories:
    data[f'cat_{cat}'] = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    data[f'main_category_{cat}'] = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])

# Add city dummy variables
cities = ['New York', 'Los Angeles', 'San Francisco', 'Chicago', 'Houston']
for city in cities:
    data[f'city_requested_{city}'] = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])

# Create target variable (popularity)
# Higher review count, delivery, pickup, and certain categories increase popularity
popularity_score = (
    data['review_count'] * 0.01 +
    data['has_delivery'] * 0.3 +
    data['has_pickup'] * 0.2 +
    data['has_reservation'] * 0.1 +
    data['price_num'] * 0.1 +
    np.random.normal(0, 0.1, n_samples)
)

data['rating_binary'] = (popularity_score > popularity_score.median()).astype(int)

# Create DataFrame
df = pd.DataFrame(data)

# Prepare features and target
feature_cols = [col for col in df.columns if col != 'rating_binary']
X = df[feature_cols]
y = df['rating_binary']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = HistGradientBoostingClassifier(
    max_depth=6,
    learning_rate=0.1,
    max_iter=300,
    random_state=42
)

model.fit(X_train, y_train)

# Save model
joblib.dump(model, "hgb_final.pkl")

print("Sample model created and saved as 'hgb_final.pkl'")
print(f"Model accuracy: {model.score(X_test, y_test):.3f}")
print(f"Features used: {len(feature_cols)}")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
