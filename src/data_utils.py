
import pandas as pd
import numpy as np
import os

def load_data(filepath=None):
    """
    Loads data. 
    If filepath is provided, loads that.
    Else tries to load from data/raw/housing.csv.
    """
    if filepath and os.path.exists(filepath):
        return pd.read_csv(filepath)
    
    # Default to raw data if available
    # Assuming this file is in src/, so .. goes to root
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(base_dir, '..', 'data', 'raw', 'housing.csv')
    raw_path = os.path.abspath(raw_path)
    
    if os.path.exists(raw_path):
        print(f"Loading raw data from {raw_path}")
        df = pd.read_csv(raw_path)
        
        # Handle missing values (total_bedrooms often has some)
        if df.isna().sum().sum() > 0:
            print("Filling missing values...")
            # Simple imputation
            df = df.fillna(df.mean(numeric_only=True))
        
        # The Golden Model expects specific numeric features and likely doesn't use ocean_proximity
        # based on our inspection of feature_names_in_
        if 'ocean_proximity' in df.columns:
            df = df.drop(columns=['ocean_proximity'])
            
        return df
    else:
        # Fallback to sklearn if raw not found
        from sklearn.datasets import fetch_california_housing
        print("Raw data not found, fetching from sklearn (Note: Features might differ from raw)...")
        data = fetch_california_housing(as_frame=True)
        df = data.frame
        # Rename to match raw structure slightly if needed, but risky
        rename_map = {
            'MedInc': 'median_income',
            'HouseAge': 'housing_median_age',
            'AveRooms': 'average_rooms', # Mismatch with total_rooms
            'AveBedrms': 'average_bedrooms', # Mismatch with total_bedrooms
            'Population': 'population',
            'AveOccup': 'ave_occup', # Mismatch with households
            'Latitude': 'latitude',
            'Longitude': 'longitude',
            'MedHouseVal': 'median_house_value'
        }
        df = df.rename(columns=rename_map)
        return df

def save_data(df, filepath):
    """Saves data to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
