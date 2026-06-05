# extreme_weather_model.py (FIXED)
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("EXTREME WEATHER PREDICTION MODEL")
print("=" * 60)

# Load dataset
print("\n1. Loading dataset...")
df = pd.read_csv('extreme_events.csv')
print(f"   Loaded {len(df)} records")

# Prepare features
print("\n2. Preparing features...")
feature_columns = ['Year', 'Month', 'Temperature_Anomaly_C', 'Precipitation_mm', 
                   'Humidity_pct', 'Wind_Speed_kmh', 'Risk_Score']

X = df[feature_columns].copy()
y = df['Extreme_Event']
regions = df['Region']

# Encode region as numeric feature
label_encoder = LabelEncoder()
region_encoded = label_encoder.fit_transform(regions)
X['Region_Code'] = region_encoded

print(f"   Features: {list(X.columns)}")
print(f"   Target: Extreme Event (0=No, 1=Yes)")
print(f"   Class distribution:\n{y.value_counts()}")

# Split data
print("\n3. Splitting data into train (80%) and test (20%)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples: {len(X_test)}")

# Scale features
print("\n4. Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
print("\n5. Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)
print("   Model training complete!")

# Evaluate
print("\n6. Evaluating model...")
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Get unique classes in test set
unique_classes = sorted(y_test.unique())
print(f"\n   Classes in test set: {unique_classes}")

# Classification report with proper labels
print(f"\n   Classification Report:")
if len(unique_classes) == 2:
    print(classification_report(y_test, y_pred, target_names=['No Event', 'Extreme Event']))
else:
    print(classification_report(y_test, y_pred))

# Confusion Matrix
print(f"\n   Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
print("\n7. Feature Importance:")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
for _, row in feature_importance.iterrows():
    print(f"   {row['Feature']}: {row['Importance']:.4f}")

# Save model and scaler
print("\n8. Saving model...")
joblib.dump(model, 'extreme_weather_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoder, 'region_encoder.pkl')
print("   Model saved as 'extreme_weather_model.pkl'")
print("   Scaler saved as 'scaler.pkl'")
print("   Region encoder saved as 'region_encoder.pkl'")

print("\n" + "=" * 60)
print("MODEL READY FOR PREDICTIONS!")
print("=" * 60)

# Quick test prediction
print("\nTesting model with sample prediction...")
sample = X_test.iloc[[0]]
sample_scaled = scaler.transform(sample)
pred = model.predict(sample_scaled)[0]
prob = model.predict_proba(sample_scaled)[0]
print(f"Sample prediction: {'Extreme Event' if pred == 1 else 'No Event'}")
print(f"Probability: {prob[pred]*100:.1f}%")