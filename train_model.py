import requests
import pandas as pd
import numpy as np
import time
import ast
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
import os

# === API CONFIG ===
API_KEY = "FWkXMFC6Nf3fZ06OlB2L95SS4WchPVfyGw3-j8AY81NfHLvErmoHiJjU2ojNh8cUPWm2wDB9ofZ5tclYDNJoWuBHFyv2DBF52kon7o6h8VUnIbwLDG67cGDBmWvAaHYx"  # 🔑 ваш API ключ
HEADERS = {"Authorization": f"Bearer {API_KEY}"}
BASE_URL = "https://api.yelp.com/v3/businesses/search"

def fetch_businesses(city, term="restaurant", max_results=200):
    all_results = []
    offset = 0
    limit = 50

    while offset < max_results:
        params = {"term": term, "location": city, "limit": limit, "offset": offset}
        r = requests.get(BASE_URL, headers=HEADERS, params=params)

        if r.status_code != 200:
            print("Error:", r.status_code, r.text)
            break

        data = r.json().get("businesses", [])
        if not data:
            break

        all_results.extend(data)
        offset += limit
        time.sleep(0.2)

    df_city = pd.json_normalize(all_results)
    df_city["city_requested"] = city
    return df_city

# === FETCH DATA ===
cities = ["New York", "Los Angeles", "San Francisco", "Chicago", "Houston"]
all_frames = []
for city in cities:
    print(f"Fetching {city}...")
    df_city = fetch_businesses(city, max_results=200)
    all_frames.append(df_city)

df = pd.concat(all_frames, ignore_index=True)
print("Dataset shape:", df.shape)

# === CLEANING ===
df = df.drop_duplicates(subset=["id"])
df["price"] = df["price"].fillna("unknown")
for col in ["location.address1", "location.city", "location.state"]:
    df[col] = df[col].fillna("unknown")

price_map = {"$": 1, "$$": 2, "$$$": 3, "$$$$": 4, "unknown": np.nan}
df["price_num"] = df["price"].map(price_map)

df["transactions"] = df["transactions"].astype(str)
df["has_delivery"] = df["transactions"].apply(lambda x: 1 if "delivery" in x else 0)
df["has_pickup"] = df["transactions"].apply(lambda x: 1 if "pickup" in x else 0)
df["has_reservation"] = df["transactions"].apply(lambda x: 1 if "restaurant_reservation" in x else 0)

def extract_main_category(cat_str):
    try:
        cats = ast.literal_eval(cat_str)
        if isinstance(cats, list) and len(cats) > 0:
            return cats[0]["title"]
    except:
        return "Unknown"
df["main_category"] = df["categories"].apply(extract_main_category)

# one-hot для категорий и городов
df = pd.get_dummies(df, columns=["main_category", "city_requested"], drop_first=True)

# Сохраняем названия фичей для справки
print("Названия фичей после one-hot encoding:")
feature_cols = [col for col in df.columns if col != 'rating_binary']
for i, col in enumerate(feature_cols):
    print(f"{i+1}. {col}")

# feature engineering
df["log_review_count"] = np.log1p(df["review_count"])
df["lat_round"] = df["coordinates.latitude"].round(2)
df["lon_round"] = df["coordinates.longitude"].round(2)

# === MODEL TRAINING ===
df["rating_binary"] = (df["rating"] >= 4).astype(int)

drop_cols = [
    "id","alias","url","image_url","phone","display_phone",
    "location.address1","location.address2","location.address3","location.display_address",
    "attributes.business_temp_closed","attributes.menu_url","attributes.open24_hours","attributes.waitlist_reservation",
    "name","categories","business_hours","location.state","location.country",
    "coordinates.latitude","coordinates.longitude","rating"
]
df.drop(columns=drop_cols, inplace=True, errors="ignore")

X = df.drop(columns=["rating_binary"]).select_dtypes(include=["int64","float64","uint8"])
y = df["rating_binary"]

X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.1, max_iter=300, random_state=42)
model.fit(X_train, y_train)

# === SAVE MODEL ===
joblib.dump(model, "hgb_final.pkl")
print("✅ Model trained and saved as hgb_final.pkl")
print(f"📊 Training samples: {len(X_train)}")
print(f"📊 Test samples: {len(X_test)}")
print(f"📊 Features: {len(X.columns)}")
print(f"📊 Model accuracy: {model.score(X_test, y_test):.3f}")
print(f"📊 Feature names: {list(X.columns)}")
