#!/usr/bin/env python3
import argparse, sys, os, joblib
import pandas as pd
import numpy as np

MODEL_PATH = 'model.pkl'
LE_CITY_PATH = 'le_city.pkl'
LE_SEASON_PATH = 'le_season.pkl'
CITY_STATS_PATH = 'city_stats.pkl'
AQI_ORDER = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']
FEATURE_COLS = ['PM2.5', 'NO2', 'month', 'day_of_week', 'is_weekend', 'PM2.5_NO2_ratio', 'PM2.5_NO2_sum', 'is_lockdown', 'City_Code', 'Season_Code', 'city_median_pm25']

def engineer_features(df):
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['PM2.5_NO2_ratio'] = df['PM2.5'] / (df['NO2'] + 0.1)
    df['PM2.5_NO2_sum'] = df['PM2.5'] + df['NO2']
    df['is_lockdown'] = ((df['Date'] >= "2020-03-24") & (df['Date'] <= "2020-05-31")).astype(int)
    if os.path.exists(CITY_STATS_PATH):
        city_stats = joblib.load(CITY_STATS_PATH)
        df['city_median_pm25'] = df['City'].map(city_stats).fillna(df['PM2.5'].median())
    else: df['city_median_pm25'] = df['PM2.5'].median()
    if os.path.exists(LE_CITY_PATH):
        le_city = joblib.load(LE_CITY_PATH)
        df['City_Code'] = le_city.transform(df['City'])
    if os.path.exists(LE_SEASON_PATH):
        le_season = joblib.load(LE_SEASON_PATH)
        df['Season_Code'] = le_season.transform(df['season'])
    return df

def predict(input_path, output_path):
    if not os.path.exists(MODEL_PATH): sys.exit("Model missing.")
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(input_path)
    df_fe = engineer_features(df)
    X = df_fe[FEATURE_COLS].astype(float).values
    preds = model.predict(X)
    out = df[['City', 'StationId', 'Date']].copy()
    out['AQI_Bucket'] = [AQI_ORDER[p] for p in preds]
    out.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', required=True)
    parser.add_argument('--output', '-o', default='output.csv')
    args = parser.parse_args()
    predict(args.input, args.output)