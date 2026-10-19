import os
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path

# Inland locations not covered by ICOADS
LOCATIONS = {
    'Lake Taihu': (31.0, 120.0),
    'Lake Okeechobee': (27.0, -81.0),
    'Clear Lake': (39.0, -123.0),
    'Utah Lake': (40.2, -111.8),
    'Lake Winnipeg': (52.5, -97.5),
    'Lake Chaohu': (31.5, 117.5),
    'Lake Dianchi': (24.8, 102.7),
    'Salton Sea': (33.3, -115.8)
}

# ICOADS Format Columns
ICOADS_COLS = ['year', 'month', 'latitude', 'longitude', 'variable', 'qc_filter', 'mean', 'std_dev', 'n_obs', 'median', 'sextile_1', 'sextile_2', 'sextile_4', 'sextile_5']

def fetch_era5_hourly(lat, lon, start_date='2022-01-01', end_date='2024-12-31'):
    """Fetch hourly ERA5 reanalysis data via Open-Meteo API."""
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&hourly=temperature_2m,wind_speed_10m,surface_pressure,cloud_cover&timezone=UTC"
    
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        df = pd.DataFrame(data['hourly'])
        df['time'] = pd.to_datetime(df['time'])
        df['year'] = df['time'].dt.year
        df['month'] = df['time'].dt.month
        
        # Rename to match standard variables
        df = df.rename(columns={
            'temperature_2m': 'air_temp',
            'wind_speed_10m': 'wind_speed',
            'surface_pressure': 'sea_level_pressure',
            'cloud_cover': 'total_cloudiness'
        })
        return df
    else:
        print(f"Failed to fetch data for {lat}, {lon}: {response.text}")
        return None

def calculate_icoads_stats(df_monthly, var_name, lat, lon, year, month):
    """Calculate ICOADS standard statistics (mean, median, std_dev, sextiles)."""
    values = df_monthly[var_name].dropna()
    if len(values) == 0:
        return None
        
    return {
        'year': year,
        'month': month,
        'latitude': lat,
        'longitude': lon,
        'variable': var_name,
        'qc_filter': 1,  # Standard pass
        'mean': np.round(np.mean(values), 2),
        'std_dev': np.round(np.std(values), 2),
        'n_obs': len(values),
        'median': np.round(np.median(values), 2),
        'sextile_1': np.round(np.percentile(values, 16.67), 2),
        'sextile_2': np.round(np.percentile(values, 33.33), 2),
        'sextile_4': np.round(np.percentile(values, 66.67), 2),
        'sextile_5': np.round(np.percentile(values, 83.33), 2)
    }

def main():
    print("🌍 Scraping ERA5 Terrestrial Climate Data for Inland Lakes...")
    all_records = []
    
    for loc_name, (lat, lon) in LOCATIONS.items():
        print(f"  Fetching data for {loc_name} ({lat}, {lon})...")
        df_hourly = fetch_era5_hourly(lat, lon)
        
        if df_hourly is not None:
            # Group by year and month
            for (year, month), group in df_hourly.groupby(['year', 'month']):
                for var in ['air_temp', 'wind_speed', 'sea_level_pressure', 'total_cloudiness']:
                    if var in group.columns:
                        stats = calculate_icoads_stats(group, var, lat, lon, year, month)
                        if stats:
                            all_records.append(stats)
                            
        time.sleep(1) # Be polite to the API
        
    if all_records:
        df_out = pd.DataFrame(all_records, columns=ICOADS_COLS)
        
        out_dir = Path("/Users/maankumawat15/Downloads/DL Project Datasets/International Comprehensive Ocean-Atmosphere Data Set (ICOADS) - Climate Detection")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "supplemental_inland_climate_2022_2024.csv"
        
        df_out.to_csv(out_file, index=False)
        print(f"\n✅ Successfully scraped and formatted data!")
        print(f"💾 Saved exactly in ICOADS format to: {out_file}")
        print(f"📊 Total Records: {len(df_out)}")
    else:
        print("No data was retrieved.")

if __name__ == "__main__":
    main()
