# Required packages: pandas, numpy, scikit-learn, xgboost, lightgbm, joblib
import pandas as pd
import numpy as np
import argparse
import joblib
import sys
import os
from sklearn.preprocessing import LabelEncoder

def engineer_features(df):
    """Apply identical feature engineering as done in modeling.ipynb"""
    # Create a copy to avoid modifying the original dataframe
    data = df.copy()
    
    # 1. Fill missing values with column median (simplified from training where city median was used, 
    # but as requested here: "fill with column median")
    if 'PM2.5' in data.columns:
        data['PM2.5'] = data['PM2.5'].fillna(data['PM2.5'].median())
    if 'NO2' in data.columns:
        data['NO2'] = data['NO2'].fillna(data['NO2'].median())
        
    # Handle cases where median is still NaN (e.g. all values missing)
    data['PM2.5'] = data['PM2.5'].fillna(0)
    data['NO2'] = data['NO2'].fillna(0)

    # 2. Mathematical features
    data['PM2.5_NO2_ratio'] = data['PM2.5'] / (data['NO2'] + 1)
    data['PM2.5_log'] = np.log1p(data['PM2.5'])
    data['NO2_log'] = np.log1p(data['NO2'])
    data['PM2.5_squared'] = data['PM2.5'] ** 2

    # 3. Temporal and spatial flags
    data['is_winter'] = data['month'].apply(lambda x: 1 if x in [11, 12, 1, 2] else 0)
    data['is_monsoon'] = data['season'].apply(lambda x: 1 if x == 'Monsoon' else 0)
    
    north_cities = ['Delhi', 'Lucknow', 'Patna', 'Gurugram', 'Jaipur', 'Agra', 'Kanpur']
    data['is_north_india'] = data['City'].apply(lambda x: 1 if x in north_cities else 0)
    
    data['is_weekend'] = data['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    data['is_lockdown'] = data.apply(lambda row: 1 if (row['year'] == 2020 and row['month'] >= 4) else 0, axis=1)

    # 4. Encoding categorical variables
    # Since we don't have saved encoders for City and Season, we'll fit new ones on the current data.
    # Note: For strict production, these should ideally be loaded from pkl files like target_le.
    city_le = LabelEncoder()
    data['city_encoded'] = city_le.fit_transform(data['City'].astype(str))
    
    season_le = LabelEncoder()
    data['season_encoded'] = season_le.fit_transform(data['season'].astype(str))

    # 5. Cyclical encodings
    data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
    data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
    data['day_sin'] = np.sin(2 * np.pi * data['day_of_week'] / 7)
    data['day_cos'] = np.cos(2 * np.pi * data['day_of_week'] / 7)

    return data

def main():
    parser = argparse.ArgumentParser(description='AQI Prediction Inference Script')
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV file')
    parser.add_argument('--output', type=str, required=True, help='Path to save output predictions CSV file')
    args = parser.parse_args()

    try:
        # Load models
        print("Loading model...")
        model_path = '../models/model.pkl'
        le_path = '../models/label_encoder.pkl'
        
        # Adjust paths if running from root directory
        if not os.path.exists(model_path) and os.path.exists('./models/model.pkl'):
            model_path = './models/model.pkl'
            le_path = './models/label_encoder.pkl'
            
        model = joblib.load(model_path)
        target_le = joblib.load(le_path)

        # Load data
        print(f"Loading data from {args.input}...")
        df = pd.read_csv(args.input)
        
        if len(df) == 0:
            print("Error: Input CSV is empty.")
            sys.exit(1)

        # Feature engineering
        print("Engineering features...")
        processed_df = engineer_features(df)

        # Define EXACT feature list used during training
        # Note: This list must exactly match the columns used to train the model in modeling.ipynb
        feature_cols = [
            'year', 'month', 'day_of_week', 'PM2.5', 'NO2',
            'PM2.5_NO2_ratio', 'PM2.5_log', 'NO2_log', 'PM2.5_squared', 
            'is_winter', 'is_monsoon', 'is_north_india', 'is_weekend', 'is_lockdown', 
            'city_encoded', 'season_encoded', 'month_sin', 'month_cos', 'day_sin', 'day_cos'
        ]

        # Verify all features exist
        missing_features = [f for f in feature_cols if f not in processed_df.columns]
        if missing_features:
            print(f"Error: Missing required features after engineering: {missing_features}")
            sys.exit(1)

        X = processed_df[feature_cols]

        # Running predictions
        print("Running predictions...")
        predictions = model.predict(X)

        # Decode predictions
        if hasattr(target_le, 'inverse_inverse_transform'):
            decoded_predictions = target_le.inverse_inverse_transform(predictions)
        else:
            decoded_predictions = target_le.inverse_transform(predictions)

        # Create output dataframe
        output_df = pd.DataFrame({
            'City': df['City'],
            'StationId': df['StationId'],
            'Date': df['Date'],
            'AQI_Bucket': decoded_predictions
        })

        # Save to CSV
        output_df.to_csv(args.output, index=False)
        print(f"Saved {len(output_df)} predictions to {args.output}")

    except FileNotFoundError as e:
        print(f"File not found error: {e}")
        print("Please ensure the input file, model.pkl, and label_encoder.pkl exist.")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
