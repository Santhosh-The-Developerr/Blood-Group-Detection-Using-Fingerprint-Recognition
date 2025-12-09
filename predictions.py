import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load the trained model
model = tf.keras.models.load_model('./model/my_model.h5')

# Define class labels (update if needed)
class_names = ['A+', 'A-', 'B+', 'B-', 'O+', 'O-', 'AB+', 'AB-']  # Ensure this matches training class names

# Function to preprocess the image
def preprocess_image(image_path):
    img = load_img(image_path, target_size=(64, 64))  # Resize to match model input size
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Function to predict blood group
def predict_blood_group(image_path):
    img_array = preprocess_image(image_path)
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)  # Get the class index with highest probability
    predicted_blood_group = class_names[predicted_class]
    
    print(f"Predicted Blood Group: {predicted_blood_group}")

# Example usage: Provide the path to your fingerprint image
image_path = "fingerprint_dataset/O_pos/cluster_6_30.BMP"  # Change this to your image path
predict_blood_group(image_path)
