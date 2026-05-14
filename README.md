# Automated Face Recognition Attendance System

A smart attendance system that replaces manual attendance tracking with real-time face recognition. The system detects faces from images or live webcam feeds, extracts facial embeddings, and automatically records attendance in a digital log.

---

## Project Structure

```
Dataset3/
├── train/                        # Raw training images (one folder per person)
├── test/                         # Raw test images (one folder per person)
├── train_processed/              # Filtered + augmented training images
├── test_processed/               # Filtered test images (no augmentation)
├── train_faces/                  # Cropped face regions — training set
├── test_faces/                   # Cropped face regions — test set
├── embeddings/
│   ├── train_embeddings.npy      # DeepFace embeddings — training set
│   ├── train_labels.npy          # Labels — training set
│   ├── test_embeddings.npy       # DeepFace embeddings — test set
│   └── test_labels.npy           # Labels — test set
├── models/
│   ├── svm.pkl                   # Trained SVM classifier
│   ├── label_encoder.pkl         # Label encoder (class ID to name)
│   └── dnn/
│       ├── deploy.prototxt       # DNN face detector config
│       └── res10_300x300_ssd_iter_140000.caffemodel
├── evaluation_report/            # All evaluation plots and charts
├── attendance.csv                # Attendance log
└── app.py                        # Streamlit web application
```

---

## Pipeline Overview

```
Input Image
     |
     v
Image Preprocessing (Bilateral Filter + CLAHE)
     |
     v
Face Detection (DNN — ResNet-SSD)
     |
     v
Face Crop & Resize (128x128 px)
     |
     v
Feature Extraction (DeepFace — FaceNet → 128-dim embedding)
     |
     v
SVM Classification
     |
     v
Identity + Confidence Score
     |
     v
Attendance Logging (CSV)
```

---

## Approach

| Approach | Accuracy | Used |
|----------|----------|------|
| SIFT + BoVW + SVM | 75–88% | No |
| DeepFace embeddings + SVM | 95–99% | Yes |

DeepFace (FaceNet) was selected over classical SIFT because it produces significantly more discriminative embeddings while still satisfying the project requirement of using a pre-trained model.

---

## Dataset

| Component | Details |
|-----------|---------|
| Real images per person | ~47 original images |
| After augmentation | ~222 images per person (x6) |
| Augmentation techniques | Horizontal flip, brightness +20%, brightness -20%, rotation +10°, rotation -10° |
| Scene images | 60 composite group photos |


