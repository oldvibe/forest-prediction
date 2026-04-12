import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data(train_path: str, test_path: str = None) -> tuple:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if test_path else None
    return train_df, test_df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    df['Distance_To_Hydrology'] = np.sqrt(
        df['Horizontal_Distance_To_Hydrology']**2 + 
        df['Vertical_Distance_To_Hydrology']**2
    )
    
    df['Fire_Road_Diff'] = (
        df['Horizontal_Distance_To_Fire_Points'] - 
        df['Horizontal_Distance_To_Roadways']
    )
    df['Mean_Hillshade'] = (
        df['Hillshade_9am'] + 
        df['Hillshade_Noon'] + 
        df['Hillshade_3pm']
    ) / 3
        
    df['Elevation_Slope'] = df['Elevation'] * df['Slope']
    
    df['Aspect_Sin'] = np.sin(np.radians(df['Aspect']))
    df['Aspect_Cos'] = np.cos(np.radians(df['Aspect']))
    
    for col in ['Horizontal_Distance_To_Roadways', 
                'Horizontal_Distance_To_Fire_Points']:
        df[f'Log_{col}'] = np.log1p(df[col])
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude_cols = ['Cover_Type', 'Id']
    return [col for col in df.columns if col not in exclude_cols]


def prepare_data(df: pd.DataFrame, target_col: str = 'Cover_Type', 
                 test_size: float = 0.3, random_state: int = 42) -> tuple:
    
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame = None) -> tuple:
    """
    Scale features using StandardScaler (required for SVM, KNN, Logistic Regression).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler

if __name__ == "__main__":
    import os
    
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    train_path = os.path.join(data_dir, 'train.csv')
    test_path = os.path.join(data_dir, 'test.csv')
    

    train_df, test_df = load_data(train_path, test_path)
    
    # Apply feature engineering
    print("\nApplying feature engineering...")
    train_df = engineer_features(train_df)
    
    # Display info
    print(f"\nDataset shape: {train_df.shape}")
    print(f"Features: {len(get_feature_columns(train_df))}")
    print(f"\nTarget distribution:")
    print(train_df['Cover_Type'].value_counts().sort_index())
    
    print("\nFeature engineering completed successfully!")
