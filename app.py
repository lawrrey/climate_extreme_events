# app.py (with explicit template path)
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

# Get the absolute path to the current directory
base_dir = os.path.dirname(os.path.abspath(__file__))
template_dir = os.path.join(base_dir, 'templates')

# Create Flask app with explicit template folder
app = Flask(__name__, template_folder=template_dir)

print(f"Looking for templates in: {template_dir}")
print(f"Templates folder exists: {os.path.exists(template_dir)}")
print(f"Files in templates folder: {os.listdir(template_dir) if os.path.exists(template_dir) else 'Folder not found'}")

# Load model and preprocessors
print("Loading model...")
model = joblib.load(os.path.join(base_dir, 'extreme_weather_model.pkl'))
scaler = joblib.load(os.path.join(base_dir, 'scaler.pkl'))
region_encoder = joblib.load(os.path.join(base_dir, 'region_encoder.pkl'))

feature_names = ['Year', 'Month', 'Temperature_Anomaly_C', 'Precipitation_mm', 
                 'Humidity_pct', 'Wind_Speed_kmh', 'Risk_Score', 'Region_Code']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        year = int(request.form['year'])
        month = int(request.form['month'])
        region = request.form['region']
        temp_anomaly = float(request.form['temp_anomaly'])
        precipitation = float(request.form['precipitation'])
        humidity = float(request.form['humidity'])
        wind_speed = float(request.form['wind_speed'])
        risk_score = float(request.form['risk_score'])
        
        try:
            region_code = region_encoder.transform([region])[0]
        except:
            region_code = region_encoder.transform(['Asia'])[0]
        
        features_df = pd.DataFrame([[
            year, month, temp_anomaly, precipitation, 
            humidity, wind_speed, risk_score, region_code
        ]], columns=feature_names)
        
        features_scaled = scaler.transform(features_df)
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        if prediction == 1:
            result = {
                'event': 'extreme',
                'message': '⚠️ EXTREME WEATHER EVENT LIKELY',
                'confidence': f'{probabilities[1]*100:.1f}%',
                'probability_no_event': f'{probabilities[0]*100:.1f}%',
                'color': 'red',
                'icon': '⚠️',
                'advice': 'Monitor weather alerts, prepare emergency kit, follow evacuation orders if issued',
                'summary': {
                    'location': region,
                    'date': f'{month}/{year}',
                    'temp_anomaly': f'{temp_anomaly}°C',
                    'precipitation': f'{precipitation} mm',
                    'humidity': f'{humidity}%',
                    'wind_speed': f'{wind_speed} km/h'
                }
            }
        else:
            result = {
                'event': 'normal',
                'message': '✅ NO EXTREME WEATHER EVENT EXPECTED',
                'confidence': f'{probabilities[0]*100:.1f}%',
                'probability_event': f'{probabilities[1]*100:.1f}%',
                'color': 'green',
                'icon': '✅',
                'advice': 'Normal conditions expected. Stay informed about weather updates.',
                'summary': {
                    'location': region,
                    'date': f'{month}/{year}',
                    'temp_anomaly': f'{temp_anomaly}°C',
                    'precipitation': f'{precipitation} mm',
                    'humidity': f'{humidity}%',
                    'wind_speed': f'{wind_speed} km/h'
                }
            }
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        return render_template('result.html', result={
            'event': 'error',
            'message': '❌ ERROR MAKING PREDICTION',
            'error': str(e),
            'color': 'orange',
            'icon': '❌'\[]
        })

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🌍 EXTREME WEATHER PREDICTOR WEB APP")
    print("=" * 60)
    print(f"\nTemplates folder: {template_dir}")
    print("\nServer starting...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    print("\nPress CTRL+C to stop the server")
    print("=" * 60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=8080)