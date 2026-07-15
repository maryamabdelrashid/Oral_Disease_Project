import os
import matplotlib.pyplot as plt

DATASET_PATH = "dataset"

classes = []
counts = []

for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if os.path.isdir(class_path):

        total = 0

        for root, dirs, files in os.walk(class_path):

            images = [
                f for f in files
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp")
                )
            ]

            total += len(images)

        classes.append(class_name)
        counts.append(total)

print("\nDataset Statistics\n")

for c, n in zip(classes, counts):
    print(f"{c:25} : {n}")

print(f"\nTotal Images : {sum(counts)}")

plt.figure(figsize=(10,5))

bars = plt.bar(classes, counts)

plt.title("Dataset Distribution")

plt.xlabel("Disease")

plt.ylabel("Number of Images")

plt.xticks(rotation=20)

for bar in bars:

    y = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        y + 20,
        str(y),
        ha="center"
    )

plt.tight_layout()

plt.show()