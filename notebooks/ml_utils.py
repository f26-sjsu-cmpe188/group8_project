"""Reusable machine-learning utilities for Notebook 2.

The functions in this file keep the notebook focused on the experiment
design and interpretation instead of repeating the same code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def create_logistic_pipeline(random_state: int = 42) -> Pipeline:
    """Create a scaled Logistic Regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        )),
    ])


def create_svm_pipeline() -> Pipeline:
    """Create a scaled RBF SVM pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
    ])


def create_random_forest_pipeline(random_state: int = 42) -> Pipeline:
    """Create a simple Random Forest baseline pipeline."""
    return Pipeline([
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            random_state=random_state,
        )),
    ])


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with row-wise lifestyle features.

    The high-calorie feature is intentionally a ratio because FAVC_yes is
    high-calorie-food consumption and FAF is physical-activity frequency.
    """
    X_new = X.copy()
    X_new["Activity_screen_ratio"] = X_new["FAF"] / (X_new["TUE"] + 0.1)
    X_new["HighCalorie_Activity_Ratio"] = (
        X_new["FAVC_yes"] / (X_new["FAF"] + 0.1)
    )
    X_new["Water_meal_ratio"] = X_new["CH2O"] / (X_new["NCP"] + 0.1)
    return X_new


def add_bmi_feature(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with BMI added as a benchmark feature."""
    X_new = X.copy()
    X_new["BMI"] = X_new["Weight"] / (X_new["Height"] ** 2)
    return X_new


def evaluate_predictions(
    model_name: str,
    y_true: pd.Series,
    predictions: np.ndarray,
) -> dict:
    """Return common binary-classification metrics for class 1."""
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1-score": f1_score(y_true, predictions, zero_division=0),
    }


def fit_and_evaluate(
    model_name: str,
    pipeline: Pipeline,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> dict:
    """Fit a pipeline and evaluate it on a separate evaluation set."""
    pipeline.fit(X_fit, y_fit)
    predictions = pipeline.predict(X_eval)
    return evaluate_predictions(model_name, y_eval, predictions)


def fit_evaluate_with_errors(
    model_name: str,
    pipeline: Pipeline,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> dict:
    """Fit a model and return metrics plus training/validation errors."""
    pipeline.fit(X_fit, y_fit)
    train_predictions = pipeline.predict(X_fit)
    eval_predictions = pipeline.predict(X_eval)

    result = evaluate_predictions(model_name, y_eval, eval_predictions)
    train_error = 1 - accuracy_score(y_fit, train_predictions)
    validation_error = 1 - accuracy_score(y_eval, eval_predictions)

    result["Training Error (E_in)"] = train_error
    result["Validation Error"] = validation_error
    result["Generalization Gap"] = validation_error - train_error
    return result


def cross_validate_f1(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> tuple[np.ndarray, float, float]:
    """Return fold F1 scores, their mean, and their standard deviation."""
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")
    return scores, scores.mean(), scores.std()


def plot_confusion_matrix(
    y_true: pd.Series,
    predictions: np.ndarray,
    title: str,
    cmap: str = "Purples",
) -> None:
    """Plot a binary confusion matrix."""
    matrix = confusion_matrix(y_true, predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=False,
        xticklabels=["Not Obese", "Obese"],
        yticklabels=["Not Obese", "Obese"],
    )
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.tight_layout()
    plt.show()


def plot_train_validation_error(
    y_train: pd.Series,
    train_predictions: np.ndarray,
    y_validation: pd.Series,
    validation_predictions: np.ndarray,
) -> None:
    """Plot E_in and validation error for a model fit on sub-training data."""
    errors = pd.DataFrame({
        "Dataset": ["Training (E_in)", "Validation"],
        "Error": [
            1 - accuracy_score(y_train, train_predictions),
            1 - accuracy_score(y_validation, validation_predictions),
        ],
    })

    plt.figure(figsize=(7, 5))
    ax = sns.barplot(
        data=errors,
        x="Dataset",
        y="Error",
        hue="Dataset",
        palette=["steelblue", "orange"],
        legend=False,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f")
    plt.ylim(0, 1)
    plt.title("Training and Validation Error")
    plt.ylabel("Error rate")
    plt.xlabel("")
    plt.tight_layout()
    plt.show()


def plot_model_error_comparison(error_results: pd.DataFrame) -> None:
    """Plot training and validation error for several models."""
    plot_data = error_results.melt(
        id_vars=["Model"],
        value_vars=["Training Error (E_in)", "Validation Error"],
        var_name="Dataset",
        value_name="Error",
    )

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(
        data=plot_data,
        x="Model",
        y="Error",
        hue="Dataset",
        palette=["steelblue", "orange"],
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f")
    plt.ylim(0, 1)
    plt.title("Training and Validation Error by Model")
    plt.ylabel("Error rate")
    plt.xlabel("")
    plt.tight_layout()
    plt.show()


def plot_feature_set_errors(feature_set_results: pd.DataFrame) -> None:
    """Plot training and validation error for each feature set."""
    plot_data = feature_set_results.copy()
    plot_data["Model Family"] = (
        plot_data["Model"].str.split(" - ").str[0]
    )
    plot_data = plot_data.melt(
        id_vars=["Feature set", "Model Family"],
        value_vars=["Training Error (E_in)", "Validation Error"],
        var_name="Error Type",
        value_name="Error",
    )

    feature_set_names = plot_data["Feature set"].unique()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, feature_set_name in zip(axes, feature_set_names):
        current_data = plot_data[
            plot_data["Feature set"] == feature_set_name
        ]
        sns.barplot(
            data=current_data,
            x="Model Family",
            y="Error",
            hue="Error Type",
            ax=ax,
            palette=["steelblue", "orange"],
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=2)
        ax.set_title(f"{feature_set_name}\nTraining vs. validation error")
        ax.set_xlabel("")
        ax.set_ylabel("Error rate")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)

    for ax in axes[len(feature_set_names):]:
        ax.remove()

    plt.suptitle(
        "Training and Validation Error Across Feature Sets",
        fontsize=16,
    )
    plt.tight_layout()
    plt.show()


def tune_pipeline(
    pipeline: Pipeline,
    parameter_grid: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> GridSearchCV:
    """Run F1-based grid search and return the fitted search object."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    return search
