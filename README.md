# Forest Cover Type Prediction

**A supervised machine learning pipeline for classifying seven forest cover types using geographic and cartographic measurements.**

This group project explores feature engineering, stratified validation, model comparison and batch inference using the Forest Covertype dataset. The goal is to evaluate generalization, not just training-set accuracy.

## Results at a glance

| Metric | Recorded accuracy |
| --- | ---: |
| Five-fold cross-validation | 90.36% |
| Training | 94.37% |
| Internal holdout | 91.23% |
| Final test set (530,892 rows) | 66.15% |

The values above are from the checked-in [model selection report](results/model_results.txt) and [final test report](results/test_accuracy.txt). The selected model was a Random Forest with 150 trees, maximum depth 15 and minimum leaf size 5. Both reported assignment thresholds (training accuracy below 98%, final test accuracy above 65%) were met.

![Confusion matrix](results/confusion_matrix_heatmap.png)

![Learning curve](results/learning_curve_best_model.png)

## Data and workflow

The repository contains 50,120 training rows and 530,892 final test rows with 54 predictive attributes and the target `Cover_Type`. Inputs include elevation, slope, aspect, distances to roads, water and fire points, hillshade, and one-hot wilderness and soil indicators.

~~~mermaid
flowchart LR
  A[train.csv] --> B[Feature engineering]
  B --> C[70/30 stratified split]
  C --> D[Five-fold GridSearchCV]
  D --> E[Select best CV model]
  E --> F[Internal holdout evaluation]
  E --> G[Saved classifier]
  H[test.csv] --> I[Same feature engineering]
  G --> J[Batch inference]
  I --> J
  J --> K[CSV predictions and accuracy]
~~~

Feature transformations include Euclidean hydrology distance, fire-point/road distance difference, mean hillshade, elevation-slope interaction, sine/cosine aspect encodings, and log-transformed distances to fire points and roads. The feature builder excludes the target and optional identifier from the predictor matrix.

## Model selection

| Candidate | Method |
| --- | --- |
| Random Forest | Tree ensemble, fitted without standardization |
| Gradient Boosting | Sequential ensemble |
| K-nearest neighbors | Standardized distance-based classifier |
| SVM | Standardized RBF classifier; search uses a stratified subset of up to 10,000 rows |
| Logistic Regression | Standardized linear classifier |

Scaling is included in the scikit-learn pipeline where required, so it is fitted inside cross-validation. Model selection uses accuracy and shuffled stratified five-fold validation with seed 42. The learning-curve plot uses a stratified 30% subset of the internal training data to reduce computation.

## Quick start

Clone and open the repository:

```bash
git clone https://github.com/oldvibe/forest-prediction.git
cd forest-prediction
```

The checked-in `requirements.txt` is a Linux-64 Conda environment export, not a pip requirements file. To recreate that environment:

```bash
conda create --name forest-prediction --file requirements.txt
conda activate forest-prediction
```

Alternatively, install Python, numpy, pandas, scikit-learn, matplotlib, seaborn and Jupyter in an isolated environment. Package versions can affect results and pickle compatibility.

```bash
jupyter notebook notebook/EDA.ipynb
python scripts/model_selection.py
python scripts/predict.py
```

The training step fits the candidate models and writes the model, plots and metrics under `results/`. Prediction applies the same feature engineering and writes `test_predictions.csv` with `Id` and `Cover_Type`, plus a test accuracy report when labels are available. Only load trusted pickle files; retraining is preferable when library versions differ.

## Repository map

| Path | Purpose |
| --- | --- |
| [`data/`](data/) | Prepared CSVs and original dataset information |
| [`notebook/EDA.ipynb`](notebook/EDA.ipynb) | Exploratory analysis |
| [`scripts/preprocessing_feature_engineering.py`](scripts/preprocessing_feature_engineering.py) | Input loading, features and stratified split |
| [`scripts/model_selection.py`](scripts/model_selection.py) | Grid search, evaluation and model export |
| [`scripts/predict.py`](scripts/predict.py) | Batch predictions and final accuracy |
| [`results/`](results/) | Saved reports and plots |

## Reproducibility and limitations

The separate final test set is substantially larger than the training file. Its lower accuracy is important evidence of limited generalization. This is a benchmark exercise, not a validated forestry decision system. Accuracy alone does not establish per-class reliability, and random splitting is not a test of geographical transfer to an independent region. The optional `data/prepare_data.py` creates an 80/20 split from a raw `covtype.data` file (not included) and overwrites the CSVs; it does **not** reproduce the currently committed assignment split.

## Data attribution

Forest Covertype data from the Remote Sensing and GIS Program, Department of Forest Sciences, Colorado State University. Copyright Jock A. Blackard and Colorado State University; reuse is permitted with retention of their copyright notice. Full source, donor and attribution details are preserved in [data/covtype.info](data/covtype.info).

## Group members

- **Timadmar** (Imad Marwan Tounsadi)
- **Ynaitedd** (Yasyn nait edderhm)
