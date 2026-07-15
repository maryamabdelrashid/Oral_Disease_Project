import os
import matplotlib.pyplot as plt

BASE_PATH = "dataset_split"

splits = ["train", "validation", "test"]

counts = []

for split in splits:

    total = 0

    split_path = os.path.join(BASE_PATH, split)

    for root, dirs, files in os.walk(split_path):

        total += len([
            f for f in files
            if f.lower().endswith((".jpg",".jpeg",".png",".bmp"))
        ])

    counts.append(total)

print("\nDataset Split\n")

for s, c in zip(splits, counts):
    print(f"{s:12}: {c}")

plt.figure(figsize=(7,5))

bars = plt.bar(
    ["Train","Validation","Test"],
    counts
)

plt.title("Dataset Split Distribution")

plt.ylabel("Number of Images")

for bar in bars:

    y = bar.get_height()

    plt.text(
        bar.get_x()+bar.get_width()/2,
        y+20,
        str(y),
        ha="center"
    )

plt.tight_layout()

plt.show()