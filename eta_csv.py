try:
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error
    import matplotlib.pyplot as plt
    print(" Libraries loaded!")
except ImportError as e:
    print(" Missing library. Run: pip install pandas scikit-learn numpy matplotlib joblib")
    raise

# 1. LOAD YOUR CSV FILE ───
CSV_FILE = "deliveries.csv" 

try:
    # Load data
    data = pd.read_csv(CSV_FILE)
    print(f" Loaded {len(data)} rows from '{CSV_FILE}'")
    
    # Required columns (must match your CSV)
    REQUIRED = ['distance', 'traffic_level', 'time_of_day', 'delivery_time']
    missing = [col for col in REQUIRED if col not in data.columns]
    if missing:
        raise ValueError(f" Missing columns: {missing}. Found: {list(data.columns)}")
    
    # Clean: remove rows with missing values
    clean_data = data.dropna(subset=REQUIRED).copy()
    print(f"Cleaned: {len(data)-len(clean_data)} rows removed")
    
    # Convert types
    clean_data['distance'] = pd.to_numeric(clean_data['distance'], errors='coerce')
    clean_data['time_of_day'] = pd.to_numeric(clean_data['time_of_day'], errors='coerce')
    clean_data['delivery_time'] = pd.to_numeric(clean_data['delivery_time'], errors='coerce')
    clean_data['traffic_level'] = clean_data['traffic_level'].astype(str)
    
    # Keep only valid rows
    valid_data = clean_data[
        (clean_data['distance'] > 0) & 
        (clean_data['delivery_time'] > 0) &
        (clean_data['time_of_day'] >= 0) &
        (clean_data['time_of_day'] <= 23)
    ].dropna()
    
    print(f"Final dataset: {len(valid_data)} valid deliveries")
    
except Exception as e:
    print(f"Error: {e}")
    print("\n FIX TIPS:")
    print("  - Is your CSV in the same folder?")
    print("  - Do columns match EXACTLY? (distance, traffic_level, etc.)")
    print("  - Are numbers stored as numbers (not '5 km')?")
    exit()

# 2. TRAIN MODEL ───
print("\n Training model...")
X = valid_data[['distance', 'traffic_level', 'time_of_day']]
y = valid_data['delivery_time']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# One-hot encode traffic_level
X_train_enc = pd.get_dummies(X_train, columns=['traffic_level'], drop_first=True)
X_test_enc = pd.get_dummies(X_test, columns=['traffic_level'], drop_first=True)

# Align columns (in case test set has fewer categories)
X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join='left', axis=1, fill_value=0)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_enc, y_train)

# 3. EVALUATE ───
y_pred = rf.predict(X_test_enc)
mae = mean_absolute_error(y_test, y_pred)
print(f"Model Performance: MAE = {mae:.2f} minutes")

# 4. PREDICTIONS ───
print("\nExample Predictions:")
examples = pd.DataFrame({
    'distance': [2.0, 8.0, 1.5, 5.0, 12.0],
    'traffic_level': ['Low', 'High', 'Medium', 'Medium', 'High'],
    'time_of_day': [10, 13, 18 , 9, 20]
})

# Encode examples same as training
examples_enc = pd.get_dummies(examples, columns=['traffic_level'], drop_first=True)
examples_enc = examples_enc.reindex(columns=X_train_enc.columns, fill_value=0)

preds = rf.predict(examples_enc)
for i, (idx, row) in enumerate(examples.iterrows()):
    print(f"  {i+1}. {row['distance']} km, {row['traffic_level']}, {row['time_of_day']}:00 → {preds[i]:.1f} mins")

print("\n Done! Your ETA model is ready.")
print(f" Try: Put your data in '{CSV_FILE}' and run again!")