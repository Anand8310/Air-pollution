
import pandas as pd
import sys
import os

# Add the project directory to python path
sys.path.append('c:/Users/gowda/Downloads/AIR POLLUTION/AIR POLLUTION')
from dataset_processor import DatasetProcessor

def verify_fix():
    processor = DatasetProcessor()
    
    # Test case 1: Simplified column names (without units)
    data1 = {
        'PM2.5': [10.0, 12.0],
        'PM10': [20.0, 22.0],
        'Ozone': [30.0, 32.0],
        'NO2': [40.0, 42.0],
        'SO2': [5.0, 6.0],
        'Date': ['2023-01-01', '2023-01-02']
    }
    df1 = pd.DataFrame(data1)
    
    # Generate sufficient data > 50 rows
    data2 = {
        'pm25': [10.0] * 60,
        'pm10': [20.0] * 60,
        'o3': [30.0] * 60,
        'no2': [40.0] * 60,
        'so2': [5.0] * 60,
        'timestamp': pd.date_range(start='2023-01-01', periods=60, freq='H')
    }
    df2 = pd.DataFrame(data2)
    
    print("Testing Case 1 (Simple Names):")
    valid1, errors1, warnings1 = processor.validate_dataset(df1)
    print(f"Valid: {valid1}, Errors: {errors1}, Warnings: {warnings1}")
    
    print("\nTesting Case 2 (Mixed/Short Names):")
    valid2, errors2, warnings2 = processor.validate_dataset(df2)
    print(f"Valid: {valid2}, Errors: {errors2}, Warnings: {warnings2}")
    
    if valid1 and valid2:
        print("\nSUCCESS: Both validation tests passed!")
        
        # Test preprocessing renaming
        print("\nTesting Preprocessing (Renaming):")
        success, processed_data, msg = processor.preprocess_dataset(df2)
        print(f"Preprocessing Success: {success}")
        if success:
            print("Columns after processing:", list(processed_data.columns))
            # Verify required standard columns are present
            required = ['PM2.5', 'PM10', 'Ozone', 'NO2', 'SO2']
            missing = [col for col in required if col not in processed_data.columns]
            if not missing:
                print("All required columns present after renaming.")
            else:
                print(f"Missing columns after renaming: {missing}")

verify_fix()
