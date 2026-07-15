import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATASET_PATH = "dataset_split"

splits = ["train", "validation", "test"]

classes = sorted(os.listdir(os.path.join(DATASET_PATH, "train")))

data = []

for split in splits:

    counts = []

    for cls in classes:

        folder = os.path.join(DATASET_PATH, split, cls)

        total = len([
            file for file in os.listdir(folder)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        counts.append(total)

    data.append(counts)

df = pd.DataFrame(
    data,
    index=["Train", "Validation", "Test"],
    columns=classes
)

plt.figure(figsize=(10,4))

sns.heatmap(
    df,
    annot=True,
    fmt="d",
    cmap="YlOrRd",
    linewidths=0.5
)

plt.title("Dataset Split Heatmap")
plt.xlabel("Classes")
plt.ylabel("Dataset Split")

plt.tight_layout()
plt.show()