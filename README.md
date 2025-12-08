File Name: beverage_classifier_project
Author: Sebastián Badillo Romo
Date: 2025-12-07
Version: 1.0

--------------------
DESCRIPTION
--------------------
This project implements a complete image classification system using 
Transfer Learning with the MobileNetV2 convolutional neural network.  
The model is retrained to classify three beverage categories:

1. Cola  
2. Orange Juice  
3. Water  

The program uses a custom dataset collected manually for the final project.  
It trains a new classifier on top of a pretrained CNN and generates a model 
capable of predicting the beverage shown in a new image.

--------------------
HOW IT WORKS
--------------------
1. The "data_loader.py" script loads images from the structured dataset
   located in the "data/train" and "data/val" folders.

2. The "model.py" file builds a MobileNetV2-based neural network, freezes
   pretrained layers, and adds a new classification head for the three classes.

3. The "train.py" program trains the model using the prepared dataset
   and saves the final classifier in the "models/beverage_classifier.keras"
   file along with "metadata.json".

4. The "predict.py" script loads the trained model and predicts the class
   of a given input image, printing both the predicted category and its confidence.

--------------------
HOW TO RUN
--------------------
1. Open a terminal and navigate to the project root directory.

2. (Optional) Create and activate a virtual environment:
      python -m venv venv
      venv\Scripts\activate      (Windows)
      source venv/bin/activate  (Mac/Linux)

3. Install dependencies with:
      pip install -r requirements.txt

4. Train the model by running:
      python src/train.py

5. Predict any image by running:
      python src/predict.py path/to/image.jpg

6. The output will display:
   - Predicted class (cola, orange_juice, or water)
   - Confidence percentage of the prediction
