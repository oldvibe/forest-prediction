import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    learning_curve,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from preprocessing_feature_engineering import load_data, engineer_features, prepare_data


RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def get_models_and_params() -> dict:
    return {
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [150],
                "max_depth": [13, 15],
                "min_samples_leaf": [5, 10],
            },
            False,
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "n_estimators": [100],
                "max_depth": [3],
            },
            False,
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [7, 9],
                "weights": ["uniform"],
            },
            True,
        ),
        "SVM": (
            SVC(random_state=RANDOM_STATE, cache_size=1000),
            {
                "C": [1.0],
                "kernel": ["rbf"],
            },
            True,
        ),
        "LogisticRegression": (
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            {
                "C": [1.0],
            },
            True,
        ),
    }

def create_pipeline(model, needs_scaling: bool) -> Pipeline:
    """
    Build a pipeline with scaling only when needed.
    """
    steps = []
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", model))
    return Pipeline(steps)


def prefix_param_grid(param_grid: dict) -> dict:
    """
    Prefix grid keys so they work inside the pipeline.
    """
    return {f"classifier__{key}": values for key, values in param_grid.items()}


def run_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    model,
    param_grid: dict,
    needs_scaling: bool,
    cv_folds: int = 5,
) -> dict:
    """
    Run 5-fold stratified grid search on one model.
    """
    print(f"\n{'=' * 60}")
    print(f"Training {model_name}")
    print(f"{'=' * 60}")

    pipeline = create_pipeline(model, needs_scaling)
    adjusted_param_grid = prefix_param_grid(param_grid)

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=adjusted_param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV accuracy: {grid_search.best_score_:.4f}")

    return {
        "model_name": model_name,
        "best_estimator": grid_search.best_estimator_,
        "best_params": grid_search.best_params_,
        "best_cv_score": grid_search.best_score_,
    }


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """
    Evaluate the fitted model on train and test data.
    """
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    conf_matrix = confusion_matrix(y_test, y_test_pred)

    print(f"\n{'=' * 60}")
    print(f"Evaluation Results for {model_name}")
    print(f"{'=' * 60}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy:  {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    return {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "confusion_matrix": conf_matrix,
        "y_test": y_test,
        "y_pred": y_test_pred,
    }


def build_confusion_matrix_df(conf_matrix: np.ndarray, class_labels: list[str]) -> pd.DataFrame:
    """
    Convert confusion matrix into a labeled DataFrame.
    """
    conf_df = pd.DataFrame(
        conf_matrix,
        index=[f"True: {label}" for label in class_labels],
        columns=[f"Predicted: {label}" for label in class_labels],
    )
    return conf_df


def plot_confusion_matrix(conf_df: pd.DataFrame, save_path: str) -> None:
    """
    Plot and save the confusion matrix heatmap.
    """
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        conf_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix", fontsize=14)
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to: {save_path}")


def plot_learning_curve_fast(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    save_path: str,
    cv_folds: int = 5,
    sample_fraction: float = 0.30,
) -> None:
    """
    Plot a faster learning curve using a stratified subset of the training set.
    This keeps the assignment requirement while reducing runtime.
    """
    print(f"\nGenerating learning curve for {model_name}...")

    X_lc, _, y_lc, _ = train_test_split(
        X_train,
        y_train,
        train_size=sample_fraction,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_sizes, train_scores, val_scores = learning_curve(
        estimator=model,
        X=X_lc,
        y=y_lc,
        train_sizes=np.linspace(0.2, 1.0, 4),
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    plt.figure(figsize=(10, 6))
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)

    plt.plot(train_sizes, train_mean, "o-", label="Training Score")
    plt.plot(train_sizes, val_mean, "o-", label="Validation Score")

    plt.xlabel("Training Set Size")
    plt.ylabel("Accuracy")
    plt.title(f"Learning Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Learning curve saved to: {save_path}")


def save_model(model, save_path: str) -> None:
    """
    Save the trained model as a pickle file.
    """
    with open(save_path, "wb") as file:
        pickle.dump(model, file)
    print(f"Model saved to: {save_path}")


def write_results_txt(
    results_dir: str,
    best_model_name: str,
    best_params: dict,
    cv_score: float,
    train_accuracy: float,
    test_accuracy: float,
) -> None:
    """
    Write results as plain text into results/model_results.txt
    """

    file_path = os.path.join(results_dir, "model_results.txt")

    content = (
        "MODEL SELECTION RESULTS\n"
        "========================\n\n"

        f"Best Model: {best_model_name}\n"
        f"Best Parameters: {best_params}\n"
        f"Cross-Validation Accuracy: {cv_score:.4f}\n"
        f"Train Accuracy: {train_accuracy:.4f}\n"
        f"Test Accuracy: {test_accuracy:.4f}\n\n"

        "ASSIGNMENT CHECKS\n"
        "-----------------\n"
        f"Train accuracy < 0.98: {'Yes' if train_accuracy < 0.98 else 'No'}\n"
        f"Test accuracy > 0.65: {'Yes' if test_accuracy > 0.65 else 'No'}\n"
    )

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(content)

    print(f"Results saved to: {file_path}")

def main() -> dict:
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, "data")
    results_dir = os.path.join(project_dir, "results")
    train_path = os.path.join(data_dir, "train.csv")

    os.makedirs(results_dir, exist_ok=True)

    # Class labels
    class_labels = [
        "1-Spruce/Fir",
        "2-Lodgepole Pine",
        "3-Ponderosa Pine",
        "4-Cottonwood/Willow",
        "5-Aspen",
        "6-Douglas-fir",
        "7-Krummholz",
    ]

    # Load data
    train_df, _ = load_data(train_path)
    print(f"Loaded training data shape: {train_df.shape}")

    # Feature engineering
    train_df = engineer_features(train_df)
    print(f"Shape after feature engineering: {train_df.shape}")

    # Split train/test from train file
    X_train_full, X_test, y_train_full, y_test = prepare_data(
        train_df,
        target_col="Cover_Type",
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    print(f"Training set shape: {X_train_full.shape}")
    print(f"Test set shape: {X_test.shape}")

    # Grid search with at least 5 folds
    cv_folds = 5
    models_and_params = get_models_and_params()
    all_results = {}

    for model_name, (model, param_grid, needs_scaling) in models_and_params.items():
        # Optimization: use a subset of data for slow SVM if needed
        X_gs, y_gs = X_train_full, y_train_full
        if model_name == "SVM" and len(X_train_full) > 10000:
            X_gs, _, y_gs, _ = train_test_split(
                X_train_full, y_train_full, train_size=10000, 
                stratify=y_train_full, random_state=RANDOM_STATE
            )
            print(f"\nSampling 10,000 points for {model_name} GridSearch...")

        result = run_grid_search(
            X_train=X_gs,
            y_train=y_gs,
            model_name=model_name,
            model=model,
            param_grid=param_grid,
            needs_scaling=needs_scaling,
            cv_folds=cv_folds,
        )
        all_results[model_name] = result

    # Select best model by CV score
    best_model_name = max(all_results, key=lambda name: all_results[name]["best_cv_score"])
    best_result = all_results[best_model_name]
    best_model = best_result["best_estimator"]

    # Refit best model on full training set if it was sampled
    if best_model_name == "SVM" and len(X_train_full) > 10000:
        print(f"\nRefitting {best_model_name} on the full training set...")
        best_model.fit(X_train_full, y_train_full)

    # Evaluate best model
    eval_results = evaluate_model(
        model=best_model,
        X_train=X_train_full,
        y_train=y_train_full,
        X_test=X_test,
        y_test=y_test,
        model_name=best_model_name,
    )

    # Assignment checks
    if eval_results["train_accuracy"] >= 0.98:
        print(
            f"\nWARNING: Train accuracy is {eval_results['train_accuracy']:.4f}, "
            "which does not satisfy the assignment constraint (< 0.98)."
        )

    if eval_results["test_accuracy"] <= 0.65:
        print(
            f"\nWARNING: Test accuracy is {eval_results['test_accuracy']:.4f}, "
            "which does not satisfy the assignment constraint (> 0.65)."
        )

    # Confusion matrix as DataFrame
    conf_df = build_confusion_matrix_df(
        eval_results["confusion_matrix"],
        class_labels,
    )

    print("\nConfusion Matrix DataFrame:")
    print(conf_df)

    # Save confusion matrix plot
    plot_confusion_matrix(
        conf_df,
        os.path.join(results_dir, "confusion_matrix_heatmap.png"),
    )

    # Plot faster learning curve for best model
    plot_learning_curve_fast(
        model=best_model,
        X_train=X_train_full,
        y_train=y_train_full,
        model_name=best_model_name,
        save_path=os.path.join(results_dir, "learning_curve_best_model.png"),
        cv_folds=5,
        sample_fraction=0.30,
    )

    # Save model
    save_model(
        best_model,
        os.path.join(results_dir, "best_model.pkl"),
    )

    # Write results to README
    write_results_txt(
        results_dir=results_dir,
        best_model_name=best_model_name,
        best_params=best_result["best_params"],
        cv_score=best_result["best_cv_score"],
        train_accuracy=eval_results["train_accuracy"],
        test_accuracy=eval_results["test_accuracy"],
    )

    print("\n" + "=" * 60)
    print("MODEL SELECTION COMPLETE")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"Best CV Score: {best_result['best_cv_score']:.4f}")
    print(f"Train Accuracy: {eval_results['train_accuracy']:.4f}")
    print(f"Test Accuracy:  {eval_results['test_accuracy']:.4f}")
    print("\nSaved files:")
    print("  - results/confusion_matrix_heatmap.png")
    print("  - results/learning_curve_best_model.png")
    print("  - results/best_model.pkl")
    print("  - README.md")

    return {
        "best_model": best_model_name,
        "best_params": best_result["best_params"],
        "cv_score": best_result["best_cv_score"],
        "train_accuracy": eval_results["train_accuracy"],
        "test_accuracy": eval_results["test_accuracy"],
    }


if __name__ == "__main__":
    summary = main()