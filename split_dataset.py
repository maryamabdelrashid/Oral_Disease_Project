import os
import shutil
import random
from pathlib import Path


random.seed(42)

SOURCE_DIR = "dataset"

OUTPUT_DIR = "dataset_split"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


os.makedirs(OUTPUT_DIR, exist_ok=True)

splits = ["train", "validation", "test"]

classes = [
    d.name for d in Path(SOURCE_DIR).iterdir()
    if d.is_dir()
]

for split in splits:
    for cls in classes:
        os.makedirs(
            os.path.join(OUTPUT_DIR, split, cls),
            exist_ok=True
        )


IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
)

for cls in classes:

    class_path = os.path.join(SOURCE_DIR, cls)

    images = []

    for root, dirs, files in os.walk(class_path):

        for file in files:

            if file.lower().endswith(IMAGE_EXTENSIONS):

                images.append(
                    os.path.join(root, file)
                )

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    print(f"\n{cls}")
    print(f"Total : {total}")
    print(f"Train : {len(train_images)}")
    print(f"Validation : {len(val_images)}")
    print(f"Test : {len(test_images)}")

    for img in train_images:

        shutil.copy2(
            img,
            os.path.join(
                OUTPUT_DIR,
                "train",
                cls,
                os.path.basename(img)
            )
        )

    for img in val_images:

        shutil.copy2(
            img,
            os.path.join(
                OUTPUT_DIR,
                "validation",
                cls,
                os.path.basename(img)
            )
        )

    for img in test_images:

        shutil.copy2(
            img,
            os.path.join(
                OUTPUT_DIR,
                "test",
                cls,
                os.path.basename(img)
            )
        )

print("\n==========================")
print("Dataset Split Finished!")
print("==========================")