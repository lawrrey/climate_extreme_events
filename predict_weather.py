# predict_weather.py
import joblib
import numpy as np
import pandas as pd

# Load model and preprocessors
print("Loading model...")
model = joblib.load('extreme_weather_model.pkl')
scaler = joblib.load('scaler.pkl')
region_encoder = joblib.load('region_encoder.pkl')

def predict_extreme_event(year, month, region, temp_anomaly, precipitation, humidity, wind_speed, risk_score):
    """
    Predict if an extreme weather event will occur
    
    Parameters:
    - year: Year (2000-2025)
    - month: Month (1-12)
    - region: Africa, Asia, Europe, North America, South America, Australia, Antarctica
    - temp_anomaly: Temperature anomaly in Celsius (0-3)
    - precipitation: Precipitation in mm (0-300)
    - humidity: Humidity percentage (0-100)
    - wind_speed: Wind speed in km/h (0-150)
    - risk_score: Calculated risk score (0-100)
    
    Returns:
    - Prediction (0=No extreme event, 1=Extreme event likely)
    - Probability percentage
    """
    
    # Encode region
    try:
        region_code = region_encoder.transform([region])[0]
    except:
        print(f"Region '{region}' not recognized. Using 'Asia' as default.")
        region_code = region_encoder.transform(['Asia'])[0]
    
    # Create feature array
    features = np.array([[year, month, temp_anomaly, precipitation, 
                          humidity, wind_speed, risk_score, region_code]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    
    return prediction, probability

def get_user_input():
    """Get input from user interactively"""
    print("\n" + "=" * 50)
    print("EXTREME WEATHER PREDICTOR")
    print("=" * 50)
    
    print("\nEnter weather conditions:")
    
    year = int(input("   Year (2000-2025): "))
    month = int(input("   Month (1-12): "))
    
    print("\n   Regions: Africa, Asia, Europe, North America, South America, Australia, Antarctica")
    region = input("   Region: ")
    
    temp_anomaly = float(input("   Temperature anomaly (0-3°C, normal=0): "))
    precipitation = float(input("   Precipitation (mm, 0-300): "))
    humidity = float(input("   Humidity (%, 0-100): "))
    wind_speed = float(input("   Wind speed (km/h, 0-150): "))
    risk_score = float(input("   Risk score (0-100, higher = more risk): "))
    
    return year, month, region, temp_anomaly, precipitation, humidity, wind_speed, risk_score

# Interactive mode
while True:
    print("\n" + "-" * 50)
    print("OPTIONS:")
    print("1. Make a prediction")
    print("2. Run example predictions")
    print("3. Exit")
    
    choice = input("\nEnter choice (1, 2, or 3): ")
    
    if choice == '1':
        try:
            year, month, region, temp_anomaly, precipitation, humidity, wind_speed, risk_score = get_user_input()
            
            prediction, probability = predict_extreme_event(
                year, month, region, temp_anomaly, precipitation, humidity, wind_speed, risk_score
            )
            
            print("\n" + "=" * 50)
            print("PREDICTION RESULT:")
            print("=" * 50)
            
            if prediction == 1:
                print(f"⚠️  EXTREME WEATHER EVENT LIKELY!")
                print(f"   Confidence: {probability[1]*100:.1f}%")
                print(f"   Probability of no event: {probability[0]*100:.1f}%")
            else:
                print(f"✅ NO EXTREME WEATHER EVENT EXPECTED")
                print(f"   Confidence: {probability[0]*100:.1f}%")
                print(f"   Probability of event: {probability[1]*100:.1f}%")
            
            print(f"\n   Based on: {temp_anomaly}°C anomaly, {precipitation}mm rain, {wind_speed}km/h wind")
            
        except Exception as e:
            print(f"Error: {e}. Please check your inputs.")
    
    elif choice == '2':
        print("\n" + "=" * 50)
        print("EXAMPLE PREDICTIONS:")
        print("=" * 50)
        
        test_cases = [
            (2024, 8, "Africa", 1.8, 45, 30, 25, 75, "High risk in Africa during August"),
            (2024, 6, "North America", 1.2, 180, 85, 65, 82, "Potential hurricane conditions"),
            (2020, 1, "Europe", 0.2, 60, 75, 20, 25, "Normal winter conditions"),
            (2023, 12, "Australia", 2.1, 10, 20, 40, 88, "Heatwave/fire risk in Australia"),
        ]
        
        for test in test_cases:
            pred, prob = predict_extreme_event(*test[:8])
            result = "⚠️ EVENT LIKELY" if pred == 1 else "✅ NO EVENT"
            print(f"\n{test[8]}:")
            print(f"   {result} (Confidence: {prob[pred]*100:.1f}%)")
    
    elif choice == '3':
        print("\nGoodbye! Stay safe! 🌍")
        break
    
    else:
        print("Invalid choice. Please enter 1, 2, or 3.")