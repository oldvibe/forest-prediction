"""
Prediction Script for Forest Cover Type Classification

This script:
1. Loads the trained best model from pickle
2. Loads and preprocesses test data
3. Makes predictions
4. Computes accuracy and saves predictions to CSV
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

# Import our preprocessing module
from preprocessing_feature_engineering import load_data, engineer_features, get_feature_columns


def load_model(model_path: str):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model


def predict_and_evaluate(model, X_test, y_test=None) -> tuple:
    
    predictions = model.predict(X_test)
    
    accuracy = None
    if y_test is not None:
        accuracy = accuracy_score(y_test, predictions)
        
    return predictions, accuracy


def save_predictions(predictions, save_path: str, ids=None):
    
    if ids is None:
        ids = range(len(predictions))
    
    df = pd.DataFrame({
        'Id': ids,
        'Cover_Type': predictions
    })
    
    df.to_csv(save_path, index=False)
    print(f"Predictions saved to: {save_path}")


def main():
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, 'data')
    results_dir = os.path.join(project_dir, 'results')
    
    test_path = os.path.join(data_dir, 'test.csv')
    model_path = os.path.join(results_dir, 'best_model.pkl')
    predictions_path = os.path.join(results_dir, 'test_predictions.csv')
    
    print("="*60)
    print("FOREST COVER TYPE PREDICTION")
    print("="*60)
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print("Please run model_selection.py first.")
        return
    
    if not os.path.exists(test_path):
        print(f"ERROR: Test data not found at {test_path}")
        print("Please ensure test.csv is in the data directory.")
        return
    
    print("\n[1/4] Loading trained model...")
    model = load_model(model_path)
    print(f"Model loaded: {type(model).__name__}")
    
    print("\n[2/4] Loading and preprocessing test data...")
    test_df = pd.read_csv(test_path)
    print(f"Test data shape: {test_df.shape}")
    
    has_target = 'Cover_Type' in test_df.columns
    
    test_df = engineer_features(test_df)
    print(f"After feature engineering: {test_df.shape}")
    
    feature_cols = get_feature_columns(test_df)
    X_test = test_df[feature_cols]
    y_test = test_df['Cover_Type'] if has_target else None
    
    print("\n[3/4] Making predictions...")
    predictions, accuracy = predict_and_evaluate(model, X_test, y_test)
    
    print(f"Total predictions: {len(predictions)}")
    print(f"Prediction distribution:")
    unique, counts = np.unique(predictions, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Class {u}: {c} ({c/len(predictions)*100:.1f}%)")
    
    print("\n[4/4] Saving results...")
    
    if accuracy is not None:
        print(f"\n*** TEST ACCURACY: {accuracy:.4f} ***")
        
        if accuracy > 0.65:
            print("✓ Accuracy meets requirement (> 0.65)")
        else:
            print("✗ Accuracy below requirement (> 0.65)")
        
        print(f"\nClassification Report:")
        class_labels = ['Spruce/Fir', 'Lodgepole', 'Ponderosa', 
                       'Cottonwood', 'Aspen', 'Douglas-fir', 'Krummholz']
        print(classification_report(y_test, predictions, target_names=class_labels))
    
    # Save predictions
    ids = test_df.get('Id', range(len(predictions)))
    save_predictions(predictions, predictions_path, ids)
    
    # Save accuracy to file
    if accuracy is not None:
        with open(os.path.join(results_dir, 'test_accuracy.txt'), 'w') as f:
            f.write(f"Test Accuracy: {accuracy:.4f}\n")
    
    print("\n" + "="*60)
    print("PREDICTION COMPLETE")
    print("="*60)
    
    return accuracy


if __name__ == "__main__":
    accuracy = main()
