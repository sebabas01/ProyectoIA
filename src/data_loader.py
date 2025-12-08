from pathlib import Path
import tensorflow as tf

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123


def get_project_root() -> Path:
    """
    Returns the project root directory.
    Assumes this file lives in: <project_root>/src/data_loader.py
    """
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """
    Returns the path to the data directory.

    Expected structure:
    <project_root>/
        data/
            train/
                cola/
                orange_juice/
                water/
            val/
                cola/
                orange_juice/
                water/
    """
    return get_project_root() / "data"


def get_datasets():
    """
    Loads the training and validation datasets from the 'data/train' and 'data/val'
    folders using image_dataset_from_directory.
    """
    data_dir = get_data_dir()
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    if not val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
    )

    class_names = train_ds.class_names

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds, class_names
