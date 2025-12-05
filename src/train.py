from pathlib import Path
import json

from data_loader import get_datasets, IMAGE_SIZE
from model import build_model

EPOCHS = 10


def get_base_dir() -> Path:
    """
    Returns the base directory of the project (where this file lives).
    """
    return Path(__file__).resolve().parent


def get_models_dir() -> Path:
    """
    Returns the path to the models directory.
    Creates the directory if it does not exist.
    """
    models_dir = get_base_dir() / "models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


def save_metadata(models_dir: Path, class_names, epochs: int):
    """
    Saves basic metadata about the trained model.
    """
    metadata = {
        "class_names": list(class_names),
        "image_size": [IMAGE_SIZE[0], IMAGE_SIZE[1]],
        "epochs": epochs,
    }

    metadata_path = models_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    """
    Main training entry point.
    """
    print("Loading datasets...")
    train_ds, val_ds, class_names = get_datasets()
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    print("Building model...")
    model = build_model(num_classes)

    print("Starting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )

    models_dir = get_models_dir()
    model_path = models_dir / "beverage_classifier.h5"
    print(f"Saving model to: {model_path}")
    model.save(model_path)

    print("Saving metadata...")
    save_metadata(models_dir, class_names, EPOCHS)

    print("Training finished successfully.")
    print("You can now use predict.py to test the model on a single image.")


if __name__ == "__main__":
    main()
