# HeptatoSeg — Liver and Tumor Segmentation Using Deep Learning

**HeptatoSeg** is a deep learning project focused on automated liver and liver tumor segmentation from CT scan images using a multi-class U-Net architecture built with PyTorch.

The project explores medical image preprocessing, 2D semantic segmentation, class imbalance handling, patient-wise validation, and model evaluation, with a particular focus on improving tumor segmentation performance.

> **Project Status:** Active Development  
> **Framework:** PyTorch  
> **Model:** 2D U-Net  
> **Task:** Multi-class Medical Image Segmentation

---

## Table of Contents

- [Overview](#overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Model Architecture](#model-architecture)
- [Training Methodology](#training-methodology)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Current Progress](#current-progress)
- [Future Improvements](#future-improvements)
- [Limitations](#limitations)
- [Disclaimer](#disclaimer)

## Overview

Liver tumors are important targets in medical image analysis. Accurate segmentation of the liver and its tumors from CT scans can support quantitative research and the development of computer-assisted imaging systems.

HeptatoSeg approaches this problem as a three-class semantic segmentation task.

Each pixel is assigned one of the following labels:

| Class | Label | Description |
|---|---:|---|
| Background | 0 | Everything outside the liver |
| Liver | 1 | Liver tissue |
| Tumor | 2 | Tumor regions within the liver |

The primary objective is to develop a segmentation model that accurately identifies both liver boundaries and comparatively smaller tumor regions.

## Objectives

- Develop a U-Net-based segmentation model using PyTorch.
- Perform preprocessing of 3D CT volumes and segmentation masks.
- Investigate the effect of severe class imbalance on tumor segmentation.
- Evaluate segmentation performance using Dice Similarity Coefficient and Intersection over Union.
- Use patient-wise data splitting to reduce data leakage.
- Investigate dataset overlap and orientation consistency before combining datasets.
- Improve tumor segmentation while controlling false-positive predictions.

## Dataset

HeptatoSeg uses two liver CT segmentation datasets.

### 1. Primary Dataset — LiTS

The primary dataset is based on the Liver Tumor Segmentation Challenge (LiTS).

- 51 matched CT volumes and segmentation masks were used in the original preprocessing workflow.
- Contains liver and tumor annotations.
- Used for initial model development and baseline evaluation.

### 2. Secondary Dataset — Medical Segmentation Decathlon (MSD), Task03 Liver

The secondary dataset is the Task03 Liver dataset.

- 123 CT volumes and corresponding segmentation masks.
- 110 tumor-positive cases and 13 liver-only cases.
- Intended to supplement the primary dataset and improve tumor representation.

**Important:** The MSD Task03 Liver dataset is derived from the LiTS cohort. Therefore, the two datasets may contain overlapping patients. A patient-level overlap audit is required before combining them for training.

The secondary dataset is not assumed to provide 123 independent additional patients.

### Dataset Availability

The datasets are not included in this repository. Users must obtain access to the original datasets and comply with their respective terms of use.

## Data Preprocessing

The preprocessing pipeline converts volumetric CT data into 2D slices suitable for U-Net training.

Current preprocessing workflow includes:

1. Loading CT volumes and segmentation masks.
2. Validating image and mask geometry.
3. Extracting 2D slices from 3D volumes.
4. Clipping CT intensities to the range [-200, 250] HU.
5. Normalizing image intensities to [0, 1].
6. Resizing images to 256 × 256 pixels.
7. Resizing segmentation masks using nearest-neighbor interpolation.
8. Preserving segmentation labels 0, 1, and 2.
9. Storing processed images and masks in HDF5 format.

### Processed Dataset Files

| File | Description |
|---|---|
| `liver_processed.h5` | Primary processed dataset |
| `hepatoseg_secondary.h5` | Secondary processed dataset |

The HDF5 files are generated during preprocessing and are not committed to the repository.

## Model Architecture

HeptatoSeg uses a 2D U-Net architecture implemented in PyTorch.

The network consists of:

- Encoder blocks for extracting spatial features.
- Double convolution blocks with Batch Normalization and ReLU activation.
- Max pooling for downsampling.
- Bottleneck layers for deeper feature extraction.
- Transposed convolutions for upsampling.
- Skip connections for preserving spatial information.
- A final output layer producing three segmentation classes.

### Architecture Overview

```text
Input CT Slice (1 × 256 × 256)
             |
             v
       Encoder Blocks
             |
             v
         Bottleneck
             |
             v
       Decoder Blocks
       + Skip Connections
             |
             v
       Output Layer
             |
             v
    3-Class Segmentation
             |
     -------------------
     |        |        |
 Background  Liver   Tumor
```

## Training Methodology

The initial training pipeline uses:

- PyTorch for model implementation.
- Adam optimizer.
- Weighted Cross-Entropy Loss to address class imbalance.
- Patient-wise training and validation splits.
- GPU acceleration through Kaggle notebooks.

The original primary dataset was divided into:

| Split | Patients |
|---|---:|
| Training | 40 |
| Validation | 11 |

The validation patient IDs are kept separate from the training patients.

Tumor segmentation is a major focus because tumor pixels represent a very small proportion of the total image pixels.

## Evaluation

Model performance is evaluated using:

- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU)
- Precision
- Recall
- False-positive analysis
- Patient-wise evaluation

### Previous Baseline Results

The following results were obtained during an earlier evaluation of the primary dataset.

| Metric | Liver | Tumor |
|---|---:|---:|
| Dice Score | 0.9435 | 0.3285 |
| IoU | 0.8959 | 0.2322 |

These are historical baseline results, not final validated results for the combined datasets.

The relatively low tumor Dice score highlights the difficulty of segmenting small tumor regions and motivates further investigation into class imbalance, false positives, and dataset composition.

## Project Structure

The repository is expected to follow a structure similar to:

```text
HeptatoSeg/
│
├── notebooks/
│   ├── preprocessing.ipynb
│   ├── training.ipynb
│   └── evaluation.ipynb
│
├── src/
│   ├── model.py
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── train.py
│   └── evaluate.py
│
├── checkpoints/
│   ├── hepatoseg_best.pth
│   └── hepatoseg_best_tumor.pth
│
├── audit/
│   ├── audit_datasets.py
│   └── AUDIT_REPORT.md
│
├── results/
│
├── requirements.txt
└── README.md
```

*This is a proposed organizational structure; actual repository files may differ.*

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| NumPy | Numerical computation |
| SimpleITK | Medical image processing |
| NiBabel | NIfTI image loading |
| h5py | HDF5 data storage |
| OpenCV | Image resizing and processing |
| Matplotlib | Visualization |
| scikit-learn | Evaluation and data utilities |
| Kaggle | GPU-based experimentation |

## Current Progress

- [x] Primary LiTS dataset preprocessing.
- [x] Initial 2D U-Net implementation.
- [x] Three-class segmentation.
- [x] Primary dataset patient-wise validation.
- [x] Initial liver and tumor baseline evaluation.
- [x] Secondary MSD Task03 Liver dataset preprocessing.
- [x] Secondary dataset geometry validation.
- [ ] Complete cross-dataset patient overlap audit.
- [ ] Verify orientation and preprocessing compatibility.
- [ ] Finalize leakage-safe combined dataset split.
- [ ] Re-evaluate existing baseline checkpoints.
- [ ] Improve tumor segmentation performance.
- [ ] Perform final patient-wise evaluation.

## Future Improvements

Planned improvements include:

1. **Dataset Integration:** Safely combine primary and secondary datasets after overlap and orientation verification.
2. **Class Imbalance:** Investigate improved loss functions and sampling strategies for underrepresented tumor pixels.
3. **Tumor Segmentation:** Improve tumor Dice and IoU while reducing false-positive predictions.
4. **Model Evaluation:** Perform detailed patient-wise and case-level error analysis.
5. **Reproducibility:** Improve preprocessing, training, and evaluation pipelines.
6. **Generalization:** Investigate model performance across different CT volumes and dataset sources.

## Limitations

- Tumor segmentation remains more challenging than liver segmentation.
- Tumor annotations occupy a small proportion of the total image pixels.
- Cross-dataset overlap and orientation compatibility require verification.
- Previously reported baseline metrics should not be interpreted as clinical performance.
- The project is an experimental research implementation and is not intended for clinical diagnosis.

## Disclaimer

HeptatoSeg is an educational and research-oriented deep learning project.

It is not a medical device and should not be used for clinical diagnosis, treatment planning, or independent medical decision-making.

## Acknowledgements

- Liver Tumor Segmentation Challenge (LiTS).
- Medical Segmentation Decathlon (MSD).
- PyTorch and the open-source medical imaging community.

---

**HeptatoSeg — Exploring Deep Learning for Liver and Tumor Segmentation.**
