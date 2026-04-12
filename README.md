# Forest Cover Type Prediction

This project uses cartographic variables to classify forest categories (Cover Types). The goal is to analyze the data, perform feature engineering, and train a machine learning model to accurately predict the forest cover type from cartographic data.

## Project Structure

```
project
│   README.md
│   requirements.txt
│
└───data/
│   │   train.csv
│   │   test.csv
│   │   covtype.info
│
└───notebook/
│   │   EDA.ipynb
│
└───scripts/
│   │   preprocessing_feature_engineering.py
│   │   model_selection.py
│   │   predict.py
│
└───results/
    │   confusion_matrix_heatmap.png
    │   learning_curve_best_model.png
    │   test_predictions.csv
    │   best_model.pkl
    │   model_results.txt
    │   test_accuracy.txt
```

## How to Run

### 1. Environment Setup
To set up the environment, ensure you have Python installed. You can install the required libraries using:
```bash
pip install -r requirements.txt
```

### 2. Exploratory Data Analysis
You can explore the data by opening the Jupyter Notebook:
```bash
jupyter notebook notebook/EDA.ipynb
```

### 3. Model Training and Selection
To perform feature engineering, cross-validation, and grid search on multiple models, run:
```bash
python scripts/model_selection.py
```
This script will:
- Load `train.csv`.
- Split it into Train (1) and Test (1) sets (30% test split).
- Perform 5-fold cross-validation and grid search on:
  - Gradient Boosting
  - Random Forest
  - KNN
  - SVM
  - Logistic Regression
- Save the best model, confusion matrix, and learning curve.

### 4. Prediction (Last Day)
To generate predictions on the final test set (`test.csv`), run:
```bash
python scripts/predict.py
```
This script will load the `best_model.pkl`, predict on `test.csv`, and save the results to `results/test_predictions.csv`.

## Implementation Details

### Scripts
- **`preprocessing_feature_engineering.py`**: Handles data loading and feature creation. Key features include:
  - **Distance to Hydrology**: Euclidean distance.
  - **Elevation minus Hydrology**: Vertical height difference.
  - **Interaction features**: Roadways and Fire points distance sums/diffs.
  - **Aspect Transformation**: Sin/Cos encoding of compass direction.
- **`model_selection.py`**: Automates model selection using `GridSearchCV`. Includes a stratified split and handles scaling for distance-based models.
- **`predict.py`**: Loads the persistent model and executes inference.

### Feature Engineering
Advanced features were engineered to improve class separation:
- `Elevation_Minus_Hyd`: Elevation difference from water sources.
- `Fire_Road_Sum`/`Fire_Road_Diff`: Combines distances to major infrastructure.
- `Mean_Hillshade`: Captures average lighting conditions throughout the day.

## Results

The best model selected was **RandomForest** with `max_depth=15` and `min_samples_leaf=5`.

### Performance Summary
| Metric | Score | Requirement | Status |
| :--- | :--- | :--- | :--- |
| **Train Accuracy** | 0.9536 | < 0.98 | ✓ Pass |
| **CV Accuracy (5-fold)** | 0.9148 | - | - |
| **Test (1) Accuracy** | 0.9230 | - | - |
| **Test (0) Accuracy (Last Day)** | 0.6615 | > 0.65 | ✓ Pass |

*Note: The test set accuracy (0.6615) was achieved on the final test set of 530,892 samples.*

### Visualizations
- **Confusion Matrix**: Heatmap in `results/confusion_matrix_heatmap.png`.
- **Learning Curve**: Plotted in `results/learning_curve_best_model.png`.

## Group Information
- **Timadmar** (Imad Marwan Tounsadi)
- **Ynaitedd** (Yasyn nait edderhm)
