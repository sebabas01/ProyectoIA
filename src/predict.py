from pathlib import Path
import sys
import json

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def get_project_root() -> Path:
    """
    Returns the project root directory.
    Assumes this file lives in: <project_root>/src/predict.py
    """
    return Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """
    Returns the path to the models directory at the project root.
    """
    return get_project_root() / "models"


def load_metadata(models_dir: Path):
    """
    Loads metadata from metadata.json.
    """
    metadata_path = models_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    return metadata


def load_trained_model(models_dir: Path):
    model_path = models_dir / "beverage_classifier.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return load_model(model_path)



def prepare_image(image_path: Path, image_size):
    """
    Loads and preprocesses an image for prediction.
    """
    img = tf.keras.preprocessing.image.load_img(
        image_path,
        target_size=(image_size[0], image_size[1]),
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = tf.expand_dims(img_array, 0)
    return img_array


def predict_image(image_path: Path):
    """
    Predicts the beverage class for a single image.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    models_dir = get_models_dir()
    metadata = load_metadata(models_dir)
    class_names = metadata["class_names"]
    image_size = metadata["image_size"]

    model = load_trained_model(models_dir)

    input_array = prepare_image(image_path, image_size)
    predictions = model.predict(input_array)
    predicted_index = int(tf.math.argmax(predictions[0]))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index])

    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/image.jpg")
        sys.exit(1)

    image_path_arg = Path(sys.argv[1])
    predict_image(image_path_arg)
