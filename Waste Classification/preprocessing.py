import os
import random
import numpy as np
import cv2
import torch
from sklearn.model_selection import train_test_split
import shutil
from PIL import Image, ImageOps
from torchvision import transforms

dataset_path = r"C:\Users\Mahmoud\Downloads\Merged Waste Classification Dataset (MWCD)\Merged Waste Classification Dataset (MWCD)\Waste_classification_dataset\final_merged_dataset"

output_path = "processed_dataset"

image_extensions = (".jpg", ".jpeg", ".png")
target_count = 2500

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

image_paths = []
labels = []

classes = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

for class_name in classes:

    class_path = os.path.join(dataset_path, class_name)

    for filename in sorted(os.listdir(class_path)):

        if filename.lower().endswith(image_extensions):

            image_path = os.path.join(class_path, filename)

            image_paths.append(image_path)
            labels.append(class_name)

class_images = {
    class_name: [
        image_path
        for image_path, label in zip(image_paths, labels)
        if label == class_name
    ]
    for class_name in classes
}

def load_image(image_path):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        return image.copy()

if os.path.exists(output_path):
    shutil.rmtree(output_path)

os.makedirs(output_path)

balanced_images = {}

for class_name in classes:

    images = class_images[class_name]

    if len(images) > target_count:

        balanced_images[class_name] = random.sample(
            images,
            target_count
        )

    else:

        balanced_images[class_name] = images.copy()

augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    )
])

def resize_and_pad(image, target_size=(224, 224)):

    image = ImageOps.pad(
        image,
        target_size,
        method=Image.Resampling.LANCZOS,
        color=(124, 116, 103)
    )

    return image

def apply_median_filter(image):

    image = np.array(image.convert("RGB"))

    filtered = cv2.medianBlur(image, 3)

    return Image.fromarray(filtered)

def apply_clahe(image):

    image = np.array(image)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_L = clahe.apply(L)

    enhanced_lab = cv2.merge((enhanced_L, A, B))

    enhanced_image = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(enhanced_image)

def apply_unsharp_mask(image, amount=0.5, sigma=1.0):

    image = np.array(image)

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigma
    )

    sharpened = cv2.addWeighted(
        image,
        1 + amount,
        blurred,
        -amount,
        0
    )

    return Image.fromarray(sharpened)

def apply_all_filters(image):

    image = apply_median_filter(image)

    image = apply_clahe(image)

    image = apply_unsharp_mask(image)

    return image

os.makedirs(output_path, exist_ok=True)

for class_name in classes:

    class_output = os.path.join(output_path, class_name)

    os.makedirs(class_output, exist_ok=True)

    original_images = balanced_images[class_name]

    missing_count = target_count - len(original_images)

    for i, image_path in enumerate(original_images):

        image = load_image(image_path)

        image = resize_and_pad(image)

        image = apply_all_filters(image)

        image.save(
            os.path.join(class_output, f"original_{i}.jpg")
        )

    for i in range(missing_count):

        image_path = random.choice(original_images)

        image = load_image(image_path)

        image = augmentation(image)

        image = resize_and_pad(image)

        image = apply_all_filters(image)

        image.save(
            os.path.join(class_output, f"augmented_{i}.jpg")
        )

tensor_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

final_images = {}

for class_name in classes:

    class_path = os.path.join(output_path, class_name)

    final_images[class_name] = sorted([
        os.path.join(class_path, filename)
        for filename in os.listdir(class_path)
        if filename.lower().endswith(".jpg")
    ])

split_ratios = [0.30, 0.25, 0.20]

split_results = {}

for test_ratio in split_ratios:

    train_images = {}
    test_images = {}

    for class_name in classes:

        images = final_images[class_name]

        train, test = train_test_split(
            images,
            test_size=test_ratio,
            random_state=42
        )

        train_images[class_name] = train
        test_images[class_name] = test

    split_results[test_ratio] = {
        "train": train_images,
        "test": test_images
    }

train_70 = split_results[0.30]["train"]
test_70 = split_results[0.30]["test"]

train_75 = split_results[0.25]["train"]
test_75 = split_results[0.25]["test"]

train_80 = split_results[0.20]["train"]
test_80 = split_results[0.20]["test"]