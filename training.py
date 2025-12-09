import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from collections import Counter
import os
import shutil
from sklearn.utils import resample
from tensorflow.keras.preprocessing.image import load_img, img_to_array, save_img
from tensorflow.keras.utils import image_dataset_from_directory
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


dataset_path = r"C:\Users\attis\OneDrive\Desktop\Final-Year-Project\fingerprint_dataset"

# Load dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    labels="inferred",
    label_mode="int",
    image_size=(64, 64),
    batch_size=32,
    shuffle=True
)

# Print TensorFlow's inferred order
print("Class order inferred by TensorFlow:", dataset.class_names)

# Step 1: Check the number of classes and their names
class_names = dataset.class_names
class_counts = Counter()
for _, labels in dataset.unbatch():
  class_counts[int(labels.numpy())] += 1

print("Class Distribution")
for i, count in class_counts.items():
  print(f"{class_names[i]}: {count}")


# Function to plot class distribution
def plot_class_distribution(class_names, class_counts):
    class_labels = [class_names[i] for i in class_counts.keys()]
    class_values = list(class_counts.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(class_labels, class_values, color='skyblue')

    for bar, value in zip(bars, class_values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(value), ha='center', va='bottom', fontsize=12)

    plt.xlabel('Class Names', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.title('Class Distribution', fontsize=16)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


plot_class_distribution(class_names, class_counts)


# Oversampling to balance dataset
max_count = max(class_counts.values())


def oversample_class(class_id, count, max_count):
    unbatched_dataset = dataset.unbatch()
    class_dataset = unbatched_dataset.filter(lambda img, lbl: tf.equal(lbl, class_id))
    repeat_factor = max_count // count + (max_count % count > 0)
    return class_dataset.repeat(repeat_factor).take(max_count)


balanced_datasets = [oversample_class(class_id, count, max_count) for class_id, count in class_counts.items()]
balanced_dataset = tf.data.Dataset.sample_from_datasets(balanced_datasets)

balanced_class_counts = Counter([int(lbl.numpy()) for _, lbl in balanced_dataset])
plot_class_distribution(class_names, balanced_class_counts)

balanced_dataset = balanced_dataset.batch(32, drop_remainder=True)

dataset_size = sum(1 for _ in balanced_dataset.unbatch())
print(f"Total dataset size: {dataset_size}")


for sample in balanced_dataset.take(10):
  print(sample[0].shape)

# Splitting Dataset
train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1
train_size = int(train_ratio * dataset_size)
val_size = int(val_ratio * dataset_size)

train_dataset = balanced_dataset.unbatch().take(train_size).batch(32, drop_remainder=True)
val_test_dataset = balanced_dataset.unbatch().skip(train_size)
val_dataset = val_test_dataset.take(val_size).batch(32, drop_remainder=True)
test_dataset = val_test_dataset.skip(val_size).batch(32, drop_remainder=True)

print(f"Training Size: {train_size}, Validation Size: {val_size}, Test Size: {dataset_size - train_size - val_size}")


# Define Model
def create_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(64, 64, 3)),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Conv2D(256, (3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.Dropout(0.5),

        tf.keras.layers.Dense(len(class_names), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


model = create_model()


history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=50,
    callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True)
    ]
)


# Evaluate the model on validation data
high_acc_eval = model.evaluate(val_dataset)
print(f"High Accuracy Model - Loss: {high_acc_eval[0]}, Accuracy: {high_acc_eval[1]}")


# Plot training & validation accuracy values
def plot_accuracy(history):
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.show()


# Call the function to display the acccuracy graph
plot_accuracy(history)


# Get predictions on the test dataset
y_true = []  # True labels
y_pred = []  # Predicted labels


# Iterate over the test dataset and collect the true and predicted labels
for images, labels in test_dataset:
  predictions = model.predict(images)
  predicted_labels = np.argmax(predictions, axis=1)  # Convert one-hot encoded predictions to class labels
  y_true.extend(labels.numpy())    # Convert tensor to numpy array and append
  y_pred.extend(predicted_labels)  # Append the predicted labels

# Convert to numpy arrays
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
report = classification_report(y_true, y_pred, target_names=class_names)
print("Classification Report:")
print(report)

# Confusion matrix
conf_matrix = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


# Save model
model.save('my_model.h5')
print("Model saved successfully.")