from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score

from data_loader import get_datasets
from predict import get_models_dir, load_trained_model


def evaluate_model() -> None:
    """
    Evaluates the trained model on the validation dataset and prints
    performance metrics: precision, recall, F1-score and support per class.
    """
    print("Loading datasets...")
    # We only need the validation dataset, but get_datasets returns both
    _, val_ds, class_names = get_datasets()

    print(f"Classes: {class_names}")

    # Load trained model
    models_dir = get_models_dir()
    model = load_trained_model(models_dir)

    y_true = []
    y_pred = []

    print("Running inference on validation set...")
    for images, labels in val_ds:
        # labels are one-hot encoded
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\n------------------------")
    print("CLASSIFICATION REPORT")
    print("------------------------")
    print(classification_report(y_true, y_pred, target_names=class_names))

    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")

    print(f"F1-Score (macro):    {f1_macro:.4f}")
    print(f"F1-Score (weighted): {f1_weighted:.4f}")
    print("------------------------\n")


if __name__ == "__main__":
    evaluate_model()
