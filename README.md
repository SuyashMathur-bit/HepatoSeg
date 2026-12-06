# HepatoSeg
### Explainable AI for Liver and Tumor Segmentation Using CT Images

HepatoSeg is a deep learning project focused on segmenting the liver and liver tumors from CT scan images using a **2D U-Net architecture**. The project explores medical image segmentation with PyTorch, image preprocessing, pixel-level classification, and explainable AI techniques.

The goal is to develop a segmentation pipeline that identifies liver and tumor regions in CT images and makes model predictions easier to inspect and understand.

## Project Overview

Medical image segmentation is an important computer vision task in which individual pixels are classified into meaningful anatomical regions.

HepatoSeg focuses on three segmentation classes:

| Class ID | Description |
|---|---|
| 0 | Background |
| 1 | Liver |
| 2 | Tumor |

The project uses CT volumes and their corresponding segmentation masks in NIfTI (`.nii`) format.

## Project Pipeline

```text
CT Volumes + Segmentation Masks
              |
              v
      Data Exploration
              |
              v
    CT Image Preprocessing
  - Intensity clipping
  - Normalization
  - 256 x 256 resizing
              |
              v
     2D Slice Extraction
              |
              v
    Patient-Level Data Split
          80:20
              |
              v
       2D U-Net Model
              |
              v
    Liver and Tumor Prediction
              |
              v
       Model Evaluation
       - Dice Score
       - IoU Score
              |
              v
       Grad-CAM Explainability
```

## Technologies Used

- **Python** – Core programming language
- **PyTorch** – Deep learning model development
- **U-Net** – Medical image segmentation architecture
- **NumPy** – Numerical operations
- **OpenCV** – Image resizing and preprocessing
- **NiBabel** – Reading NIfTI medical imaging files
- **HDF5 (h5py)** – Processed dataset storage
- **Matplotlib** – CT image and segmentation visualization
- **Kaggle Notebooks** – Development and GPU training environment

## Model Architecture

HepatoSeg uses a 2D U-Net architecture consisting of:

**1. Encoder**
- Extracts hierarchical features from CT images.
- Uses convolutional blocks, batch normalization, ReLU activation, and max pooling.

**2. Bottleneck**
- Captures deeper image representations.

**3. Decoder**
- Reconstructs spatial information through transposed convolutions.
- Uses skip connections to preserve important spatial features.

**4. Output Layer**
- Produces three output channels corresponding to background, liver, and tumor.

## Dataset and Preprocessing

The project uses CT volumes and corresponding segmentation masks stored in NIfTI format.

The preprocessing pipeline includes:

- Loading CT volumes and segmentation masks.
- Matching corresponding scans and masks using case IDs.
- Clipping CT intensity values to an initial window of `[-200, 250]`.
- Normalizing image intensities.
- Resizing images to `256 × 256`.
- Resizing segmentation masks using nearest-neighbor interpolation.
- Extracting 2D slices containing annotated regions.
- Saving processed images and masks in HDF5 format.

The dataset is split at the case level into training and validation sets to avoid patient-level data leakage.

## Model Training

The initial training configuration includes:

| Parameter | Configuration |
|---|---|
| Architecture | 2D U-Net |
| Framework | PyTorch |
| Input channels | 1 |
| Output classes | 3 |
| Input resolution | 256 × 256 |
| Batch size | 8 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Cross Entropy + Dice Loss |
| Initial training epochs | 20 |

These are baseline experimental settings and may be adjusted during development.

## Evaluation Metrics

The model is intended to be evaluated using:

- **Dice Similarity Coefficient (DSC):** Measures overlap between predicted and ground-truth segmentation regions.
- **Intersection over Union (IoU):** Measures the intersection relative to the union of predicted and actual regions.

Liver and tumor segmentation performance should be reported separately because tumor regions are typically much smaller than the liver and background.

## Explainable AI

An additional objective is to explore **Grad-CAM (Gradient-weighted Class Activation Mapping)** to visualize image regions that contribute to the model's tumor-related predictions.

This will help inspect model behavior and investigate whether predictions focus on relevant image regions.

Grad-CAM is intended as an interpretability experiment, not as clinical validation or diagnostic evidence.

## Current Development Status

- [x] CT and segmentation mask loading
- [x] Dataset exploration and label verification
- [x] CT preprocessing and normalization
- [x] 2D slice extraction
- [x] Patient-level training and validation split
- [x] 2D U-Net architecture implementation
- [x] Initial training pipeline implementation
- [ ] Complete model training and tuning
- [ ] Prediction visualization
- [ ] Dice and IoU evaluation
- [ ] Grad-CAM explainability implementation

## Future Improvements

- Improve tumor segmentation under class imbalance.
- Experiment with alternative U-Net configurations.
- Investigate Attention U-Net architectures.
- Improve segmentation performance through data augmentation.
- Explore Grad-CAM-based model interpretation.
- Compare segmentation performance across model architectures.

## Project Objective

HepatoSeg aims to explore how deep learning and explainable AI can be applied to medical image segmentation, with a particular focus on identifying liver and tumor regions in CT scans.

**Note:** This is an experimental research and learning project. It is not intended for clinical diagnosis or medical decision-making.
