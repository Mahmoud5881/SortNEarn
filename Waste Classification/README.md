# Preprocessing Pipeline

The preprocessing pipeline consists of six main stages:

## 1. Dataset Loading
- Load images from the Merged Waste Classification Dataset (MWCD).
- Convert all images to RGB format.
- Identify the nine waste classes.

## 2. Dataset Balancing
Balance each class to 2,500 images:
- **Undersampling:** Randomly reduce classes containing more than 2,500 images.
- **Augmentation:** Generate additional images for classes containing fewer than 2,500 images.

## 3. Image Augmentation
Apply soft augmentation using:
- Random Horizontal Flip.
- Random Rotation (±10°).
- Color Jitter (brightness and contrast).

## 4. Image Resizing
Resize images to **224 × 224 pixels** while preserving their aspect ratio using padding.

## 5. Image Enhancement
Apply the following filters sequentially:

1. **Median Filter:** Reduce image noise.
2. **CLAHE:** Improve local contrast.
3. **Unsharp Mask:** Enhance image sharpness.

Save all processed images to disk.

## 6. Dataset Splitting
Create three training/testing configurations:

| Experiment | Training | Testing |
|---|---:|---:|
| 1 | 70% | 30% |
| 2 | 75% | 25% |
| 3 | 80% | 20% |

Each class is split independently.

## Tensor Conversion and Normalization
Tensor conversion and ImageNet normalization are not performed during the current preprocessing script, The function is already implemented but 
They will be applied when images are loaded for model training.

## Note
Since splitting currently happens after augmentation, augmented versions of the same original image may appear in both training and testing sets. This creates a risk of data leakage.
