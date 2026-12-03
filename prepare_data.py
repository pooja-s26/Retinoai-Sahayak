
import csv
import shutil
from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# IDRiD dataset directories
DATASET_DIR = BASE_DIR / "dataset" / "Disease Grading"

TRAIN_IMAGES = DATASET_DIR / "1. Original Images" / "a. Training Set"
TEST_IMAGES = DATASET_DIR / "1. Original Images" / "b. Testing Set"
GROUNDTRUTHS = DATASET_DIR / "2. Groundtruths"

TRAIN_CSV = GROUNDTRUTHS / "a. IDRiD_Disease Grading_Training Labels.csv"
TEST_CSV = GROUNDTRUTHS / "b. IDRiD_Disease Grading_Testing Labels.csv"

OUTPUT_DIR = BASE_DIR / "data"


def find_image(folder, image_name):
    for extension in [".jpg", ".jpeg", ".png"]:
        image_path = folder / (image_name + extension)
        if image_path.exists():
            return image_path
    return None


def prepare_split(csv_path, image_folder, output_folder):
    copied = 0
    missing = 0

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_name = row["Image name"].strip()
            grade = int(row["Retinopathy grade"])

            if grade not in range(5):
                print("Invalid grade:", image_name, grade)
                continue

            source = find_image(image_folder, image_name)

            if source is None:
                missing += 1
                print("Image missing:", image_name)
                continue

            destination = output_folder / str(grade)
            destination.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source, destination / source.name)
            copied += 1

    print(f"Copied: {copied}, Missing: {missing}")


def main():
    print("Preparing IDRiD dataset...")

    prepare_split(
        TRAIN_CSV,
        TRAIN_IMAGES,
        OUTPUT_DIR / "train"
    )

    prepare_split(
        TEST_CSV,
        TEST_IMAGES,
        OUTPUT_DIR / "test"
    )

    print("\nIDRiD dataset preparation completed!")

if __name__ == "__main__":
    main()

