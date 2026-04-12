"""
Script to prepare train and test CSV files from the raw UCI data.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Column names for the covertype dataset
COLUMN_NAMES = [
    'Elevation', 'Aspect', 'Slope',
    'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology',
    'Horizontal_Distance_To_Roadways',
    'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm',
    'Horizontal_Distance_To_Fire_Points',
    'Wilderness_Area1', 'Wilderness_Area2', 'Wilderness_Area3', 'Wilderness_Area4',
    'Soil_Type1', 'Soil_Type2', 'Soil_Type3', 'Soil_Type4', 'Soil_Type5',
    'Soil_Type6', 'Soil_Type7', 'Soil_Type8', 'Soil_Type9', 'Soil_Type10',
    'Soil_Type11', 'Soil_Type12', 'Soil_Type13', 'Soil_Type14', 'Soil_Type15',
    'Soil_Type16', 'Soil_Type17', 'Soil_Type18', 'Soil_Type19', 'Soil_Type20',
    'Soil_Type21', 'Soil_Type22', 'Soil_Type23', 'Soil_Type24', 'Soil_Type25',
    'Soil_Type26', 'Soil_Type27', 'Soil_Type28', 'Soil_Type29', 'Soil_Type30',
    'Soil_Type31', 'Soil_Type32', 'Soil_Type33', 'Soil_Type34', 'Soil_Type35',
    'Soil_Type36', 'Soil_Type37', 'Soil_Type38', 'Soil_Type39', 'Soil_Type40',
    'Cover_Type'
]

def main():
    # Paths
    data_dir = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(data_dir, 'covtype.data')
    train_path = os.path.join(data_dir, 'train.csv')
    test_path = os.path.join(data_dir, 'test.csv')
    
    print("Loading raw data...")
    df = pd.read_csv(raw_path, header=None, names=COLUMN_NAMES)
    print(f"Total samples: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    
    # Split 80/20 for train/test
    print("\nSplitting data (80/20)...")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['Cover_Type']
    )
    
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    # Save to CSV
    print(f"\nSaving train.csv ({len(train_df):,} samples)...")
    train_df.to_csv(train_path, index=False)
    
    print(f"Saving test.csv ({len(test_df):,} samples)...")
    test_df.to_csv(test_path, index=False)
    
    print("\nDone! Data preparation complete.")
    print(f"Train: {train_path}")
    print(f"Test: {test_path}")

if __name__ == "__main__":
    main()
