import random
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image

# ==========================================
# Dataset Path
# ==========================================

DATASET_PATH = "dataset"

classes = sorted(os.listdir(DATASET_PATH))

# ==========================================
# Data Augmentation
# ==========================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.1),

    tf.keras.layers.RandomZoom(0.1),

    tf.keras.layers.RandomContrast(0.1)

])

# ==========================================
# Select Random Image
# ==========================================

class_name = random.choice(classes)

class_path = os.path.join(DATASET_PATH, class_name)

image_paths = []

for root, dirs, files in os.walk(class_path):

    for file in files:

        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):

            image_paths.append(os.path.join(root, file))

image_path = random.choice(image_paths)

image = Image.open(image_path).convert("RGB")

image = image.resize((224, 224))

image = np.array(image)

image = tf.expand_dims(image, axis=0)

# ==========================================
# Visualization
# ==========================================

titles = [
    "Original",
    "Flip",
    "Rotation",
    "Zoom",
    "Contrast"
]

plt.figure(figsize=(15,8))

plt.subplot(2,3,1)
plt.imshow(image[0].numpy().astype("uint8"))
plt.title("Original")
plt.axis("off")

for i in range(4):

    augmented = data_augmentation(image, training=True)

    plt.subplot(2,3,i+2)

    plt.imshow(
        augmented[0].numpy().astype("uint8")
    )

    plt.title(titles[i+1])

    plt.axis("off")

plt.suptitle(
    f"Data Augmentation ({class_name})",
    fontsize=16
)

plt.tight_layout()

plt.show()