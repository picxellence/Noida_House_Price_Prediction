import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

file_path = "noida_flats1.csv"
df = pd.read_csv(file_path)

df = df.rename(columns={
    "Area in Sqrt": "area_sqft",
    "No.of Bhk": "bhk",
    "Location": "location",
    "Price": "price_raw"
})

print("\nColumns after rename:", df.columns.tolist())

#function for conveting price to numeric value
def parse_price_to_lakh(x):
    if isinstance(x, str):
        x = x.strip()
        # remove commas and spaces
        x = x.replace(",", "").strip()
        # handle Crore
        if x.endswith("Cr"):
            num = x.replace("Cr", "").strip()
            try:
                return float(num) * 100.0   # 1 Cr = 100 Lakh
            except ValueError:
                return np.nan
        # handle Lakh
        if x.endswith("L"):
            num = x.replace("L", "").strip()
            try:
                return float(num)           # already in Lakh
            except ValueError:
                return np.nan
        # handle plain number (assume Lakh)
        try:
            return float(x)
        except ValueError:
            return np.nan
    return np.nan

df["price_lakh"] = df["price_raw"].apply(parse_price_to_lakh)

print("\nPrice conversion check:")
print(df[["price_raw", "price_lakh"]].head(15))

#Drop rows where price_lakh could not be parsed
before_rows = len(df)
df = df.dropna(subset=["price_lakh"])
after_rows = len(df)
print(f"\nDropped {before_rows - after_rows} rows with invalid price.")

#Basic EDA
print("\nBasic stats for numeric columns:")
print(df[["area_sqft", "bhk", "price_lakh"]].describe())

print("\nUnique locations count:", df["location"].nunique())
print("Sample locations:", df["location"].unique()[:10])

df_encoded = pd.get_dummies(df, columns=["location"] , drop_first=True)

X = df_encoded.drop(['price_raw', 'price_lakh'], axis=1)
y = df_encoded['price_lakh']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train BEST model (Random Forest)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, rf_model.predict(X_test)))
r2 = r2_score(y_test, rf_model.predict(X_test))
print(f"Final Model - RMSE: {rmse:.2f} Lakh, R²: {r2:.3f}")

#SAVE MODEL AND FEATURE NAMES
joblib.dump(rf_model, 'noida_price_model.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')
print("\n✅ Model saved as 'noida_price_model.pkl'")

#PREDICTION FUNCTION
def predict_price(area_sqft, bhk, location):
    """
    Predict house price in Lakh
    Example: predict_price(1500, 3, "Sector 107, Noida")
    """
    # Load model and features
    model = joblib.load('noida_price_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    
    # Create feature vector (all zeros initially)
    input_features = np.zeros(len(feature_names))
    
    # FIXED: Set known features safely
    if 'area_sqft' in feature_names:
        area_idx = list(feature_names).index('area_sqft')
        input_features[area_idx] = area_sqft
    if 'bhk' in feature_names:
        bhk_idx = list(feature_names).index('bhk')
        input_features[bhk_idx] = bhk
    
    # Handle location (one-hot encode)
    location_col = f'location_{location}'
    if location_col in feature_names:
        loc_idx = list(feature_names).index(location_col)
        input_features[loc_idx] = 1
    else:
        print(f"⚠️ Warning: Location '{location}' not in training data. Using average.")
    
    # Predict
    price_lakh = model.predict([input_features])[0]
    
    # Format result
    if price_lakh >= 100:
        price_formatted = f"{price_lakh/100:.2f} Cr"
    else:
        price_formatted = f"{price_lakh:.2f} L"
    
    return price_lakh, price_formatted

#TEST PREDICTIONS
print("\n🔮 Sample Predictions:")
print(predict_price(1500, 3, "Sector 107, Noida"))
print(predict_price(1000, 2, "Sector 50, Noida"))
print(predict_price(2500, 4, "Sector 150, Noida"))

print("\n✅ Project COMPLETE! Use predict_price() function anytime.")

