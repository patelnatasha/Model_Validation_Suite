import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential, regularizers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout


# Keep results reasonably consistent between runs.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_and_prepare_data():
    """Load the sample dataset, split it, and scale its features."""
    print("\nLoading dataset...")

    dataset = load_breast_cancer()
    features = dataset.data
    labels = dataset.target

    # First set aside the test data (20%).
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )

    # Split the remaining 80% into training (64% overall)
    # and validation (16% overall).
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train,
    )

    # Fit the scaler only on training data to avoid data leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print("Dataset shape:", features.shape)
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test, dataset


def create_model(model_type, input_size):
    """Build the baseline, dropout, or L2 neural network."""
    model = Sequential()
    model.add(tf.keras.Input(shape=(input_size,)))

    weight_penalty = None
    if model_type == "l2":
        weight_penalty = regularizers.l2(0.001)

    model.add(
        Dense(
            64,
            activation="relu",
            kernel_regularizer=weight_penalty,
        )
    )

    if model_type == "dropout":
        model.add(Dropout(0.30))

    model.add(
        Dense(
            32,
            activation="relu",
            kernel_regularizer=weight_penalty,
        )
    )
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(model_type, X_train, y_train, X_val, y_val):
    """Train one model and return its model and training history."""
    print(f"\nTraining {model_type} model...")

    model = create_model(model_type, X_train.shape[1])

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1,
    )

    return model, history


def plot_learning_curves(histories):
    """Save training and validation loss curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for name, history in histories.items():
        axes[0].plot(history.history["loss"], label=name)
        axes[1].plot(history.history["val_loss"], label=name)

    axes[0].set_title("Training Loss")
    axes[1].set_title("Validation Loss")

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.legend()
        axis.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "learning_curves.png"), dpi=150)
    plt.close(fig)


def evaluate_model(model, model_name, X_test, y_test):
    """Evaluate a model and return its scores and predicted labels."""
    probabilities = model.predict(X_test, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    scores = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
    }

    print(f"\n{model_name} results")
    print("-" * 35)
    for metric, value in scores.items():
        if metric != "Model":
            print(f"{metric:<10}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    return scores, predictions


def plot_model_comparison(results):
    """Create a bar chart comparing test metrics."""
    metric_columns = ["Accuracy", "Precision", "Recall", "F1 Score"]

    ax = results.set_index("Model")[metric_columns].plot(
        kind="bar",
        figsize=(10, 6),
    )
    ax.set_title("Test Set Model Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS_DIR, "model_comparison.png"),
        dpi=150,
    )
    plt.close()


def plot_confusion_matrix(y_test, predictions, class_names):
    """Save a confusion matrix for the dropout model."""
    matrix = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Dropout Model - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS_DIR, "confusion_matrix.png"),
        dpi=150,
    )
    plt.close()


def save_report(results):
    """Write a short report using the scores from the current run."""
    best_row = results.loc[results["F1 Score"].idxmax()]

    report_lines = [
        "MODEL VALIDATION AND REGULARIZATION REPORT",
        "=" * 45,
        "",
        "Dataset: Scikit-learn Breast Cancer Wisconsin dataset",
        "Split: 64% training, 16% validation, 20% testing",
        "Models: Baseline, Dropout (0.30), and L2 (0.001)",
        "Early stopping: validation loss, patience 10",
        "",
        "Test set results:",
        results.round(4).to_string(index=False),
        "",
        f"Highest F1 score in this run: {best_row['Model']}",
        f"F1 score: {best_row['F1 Score']:.4f}",
        "",
        "Interpretation:",
        "Compare training and validation loss curves. A large and growing",
        "gap between them can indicate overfitting. Dropout and L2 add",
        "regularization, while early stopping limits unnecessary training.",
        "The best model should be selected using validation results and",
        "then evaluated once on the held-out test set.",
        "",
        "Note: Results can vary slightly between environments and runs.",
    ]

    with open(os.path.join(RESULTS_DIR, "experiment_report.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(report_lines))


def main():
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        dataset,
    ) = load_and_prepare_data()

    models = {}
    histories = {}

    for model_type in ["baseline", "dropout", "l2"]:
        model, history = train_model(
            model_type,
            X_train,
            y_train,
            X_val,
            y_val,
        )
        models[model_type] = model
        histories[model_type] = history

    plot_learning_curves(histories)

    all_scores = []
    predictions_by_model = {}

    display_names = {
        "baseline": "Baseline",
        "dropout": "Dropout",
        "l2": "L2 Regularization",
    }

    for model_type, model in models.items():
        scores, predictions = evaluate_model(
            model,
            display_names[model_type],
            X_test,
            y_test,
        )
        all_scores.append(scores)
        predictions_by_model[model_type] = predictions

    results = pd.DataFrame(all_scores)
    print("\nFinal model comparison")
    print(results.round(4).to_string(index=False))

    results.to_csv(
        os.path.join(RESULTS_DIR, "model_comparison.csv"),
        index=False,
    )

    plot_model_comparison(results)
    plot_confusion_matrix(
        y_test,
        predictions_by_model["dropout"],
        dataset.target_names,
    )
    save_report(results)

    print("\nExperiment completed.")
    print(f"Check the '{RESULTS_DIR}' folder for plots, scores, and report.")


if __name__ == "__main__":
    main()
