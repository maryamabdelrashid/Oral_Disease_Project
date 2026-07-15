import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = "dataset"

classes = sorted(os.listdir(DATASET_PATH))

plt.figure(figsize=(15,8))

for i, class_name in enumerate(classes):

    class_path = os.path.join(DATASET_PATH, class_name)

    images = []

    for root, dirs, files in os.walk(class_path):
        for file in files:
            if file.lower().endswith((".jpg",".jpeg",".png",".bmp")):
                images.append(os.path.join(root,file))

    image_path = random.choice(images)

    image = Image.open(image_path)

    plt.subplot(2,3,i+1)
    plt.imshow(image)
    plt.title(class_name)
    plt.axis("off")

plt.tight_layout()
plt.show()