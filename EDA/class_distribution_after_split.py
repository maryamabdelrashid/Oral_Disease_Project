import os
import numpy as np
import matplotlib.pyplot as plt

BASE_PATH = "dataset_split"

splits = ["train","validation","test"]

classes = sorted(os.listdir(os.path.join(BASE_PATH,"train")))

train = []
validation = []
test = []

for cls in classes:

    train.append(
        len([
            f for f in os.listdir(os.path.join(BASE_PATH,"train",cls))
            if f.lower().endswith((".jpg",".jpeg",".png",".bmp"))
        ])
    )

    validation.append(
        len([
            f for f in os.listdir(os.path.join(BASE_PATH,"validation",cls))
            if f.lower().endswith((".jpg",".jpeg",".png",".bmp"))
        ])
    )

    test.append(
        len([
            f for f in os.listdir(os.path.join(BASE_PATH,"test",cls))
            if f.lower().endswith((".jpg",".jpeg",".png",".bmp"))
        ])
    )

x = np.arange(len(classes))

width = 0.25

plt.figure(figsize=(12,6))

plt.bar(x-width,train,width,label="Train")

plt.bar(x,validation,width,label="Validation")

plt.bar(x+width,test,width,label="Test")

plt.xticks(x,classes,rotation=20)

plt.ylabel("Images")

plt.title("Class Distribution After Dataset Split")

plt.legend()

plt.tight_layout()

plt.show()