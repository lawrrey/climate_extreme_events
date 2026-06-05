# create_dataset.py
import pandas as pd
import numpy as np
from datetime import datetime

print("Creating extreme weather events dataset...")

# Set random seed for reproducibility
np.random.seed(42)

# Create dataset
n_samples = 2000
years = np.arange(2000, 2025)
regions = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Australia', 'Antarctica']
event_types = ['Flood', 'Cyclone', 'Heatwave', 'Wildfire', 'Drought', 'Storm']

data = []

for i in range(n_samples):
    year = np.random.choice(years)
    month = np.random.randint(1, 13)
    region = np.random.choice(regions)
    
    # Temperature anomaly (global warming effect increases over time)
    temp_anomaly = np.random.normal(0.5 + (year - 2000) * 0.03, 0.3)
    
    # Precipitation (mm)
    precipitation = np.random.gamma(shape=10, scale=5)
    
    # Humidity (%)
    humidity = np.random.normal(65, 15)
    
    # Wind speed (km/h)
    wind_speed = np.random.gamma(shape=5, scale=4)
    
    # Calculate risk score based on conditions
    risk_score = (
        (temp_anomaly / 2) * 30 +
        (precipitation > 100) * 20 +
        (wind_speed > 50) * 20 +
        (humidity > 80) * 10 +
        ((year - 2000) / 25) * 20
    )
    
    # Cap risk score between 0 and 100
    risk_score = min(max(risk_score, 0), 100)
    
    # Determine if extreme event occurred
    if risk_score > 60:
        extreme_event_occurred = 1
        if region == 'Africa' and temp_anomaly > 1:
            event_type = np.random.choice(['Drought', 'Heatwave', 'Flood'], p=[0.4, 0.4, 0.2])
        elif region == 'Asia' and precipitation > 150:
            event_type = np.random.choice(['Flood', 'Cyclone', 'Storm'], p=[0.5, 0.3, 0.2])
        elif region == 'North America' and wind_speed > 60:
            event_type = np.random.choice(['Storm', 'Wildfire', 'Cyclone'], p=[0.4, 0.4, 0.2])
        elif region == 'Australia' and temp_anomaly > 1.2:
            event_type = np.random.choice(['Wildfire', 'Heatwave', 'Drought'], p=[0.5, 0.3, 0.2])
        else:
            event_type = np.random.choice(event_types)
    else:
        extreme_event_occurred = 0
        event_type = 'None'
    
    # Severity (1-5, 5 most severe)
    if extreme_event_occurred == 1:
        severity = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.2, 0.3, 0.25, 0.15])
    else:
        severity = 0
    
    data.append({
        'Year': year,
        'Month': month,
        'Region': region,
        'Temperature_Anomaly_C': round(temp_anomaly, 2),
        'Precipitation_mm': round(precipitation, 1),
        'Humidity_pct': round(humidity, 1),
        'Wind_Speed_kmh': round(wind_speed, 1),
        'Risk_Score': round(risk_score, 2),
        'Extreme_Event': extreme_event_occurred,
        'Event_Type': event_type,
        'Severity': severity
    })

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('extreme_events.csv', index=False)
print(f"Dataset created successfully!")
print(f"Shape: {df.shape}")
print(f"\nPreview:")
print(df.head())
print(f"\nClass distribution:")
print(df['Extreme_Event'].value_counts())