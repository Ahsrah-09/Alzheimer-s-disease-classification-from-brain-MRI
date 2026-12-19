# Alzheimer's Disease Classification from Brain MRI

A convolutional neural network (CNN) that classifies brain MRI scans into four stages of Alzheimer's disease. It is a capstone project in medical image processing, built with TensorFlow/Keras.

> **Disclaimer:** This is a research and learning project for screening support. It is not a medical diagnosis tool and is not clinical-grade.

## Classes
`NonDemented` · `VeryMildDemented` · `MildDemented` · `ModerateDemented`

## Dataset
[Alzheimer's Dataset (4 class of Images)](https://www.kaggle.com/) from Kaggle: 6,400 MRI images.

| Class | Images | Share |
|---|---|---|
| NonDemented | 3,200 | 50% |
| VeryMildDemented | 2,240 | 35% |
| MildDemented | 896 | 14% |
| ModerateDemented | 64 | 1% |

Split: 80% train (of which 15% is used for validation) and 20% held-out test.

## Approach
- **Preprocessing:** images read and resized to 150×150 with OpenCV
- **Augmentation:** rotation (±10°), zoom (10%), horizontal flip
- **Class imbalance:** balanced class weights via `compute_class_weight`
- **Model:** 3 × (Conv2D + MaxPooling) with 32/64/128 filters, then Flatten, Dropout (0.3), Dense (128, ReLU), Dense (4, Softmax)
- **Training:** Adam, categorical cross-entropy, batch size 32, up to 20 epochs, early stopping (patience 5, best weights restored)

## Results
Test accuracy: **52.15%** (test loss 1.0026) on 1,281 unseen images.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| MildDemented | 0.31 | 0.59 | 0.40 | 180 |
| ModerateDemented | 0.38 | 0.23 | 0.29 | 13 |
| NonDemented | 0.75 | 0.56 | 0.64 | 640 |
| VeryMildDemented | 0.45 | 0.45 | 0.45 | 448 |

The most confusion is between MildDemented and VeryMildDemented. ModerateDemented is unreliable because only 64 images exist.

## Lessons learned
An early run scored 3.43% because the data generators were built before the train/test split existed. Running the split first (in `train_model.py`) fixed it and gave 52.15%.

## Limitations
- Single dataset, so generalization to other scanners or hospitals is unknown
- Very few ModerateDemented images
- Small validation set (766 images), so validation metrics are noisy

## Future work
- Transfer learning (e.g. InceptionV3)
- Grad-CAM explainability
- More ModerateDemented data or targeted augmentation
- Longer training with a learning-rate schedule
- Testing on external scans

## Tech stack
Python · TensorFlow/Keras · OpenCV · NumPy · Matplotlib · scikit-learn

## Author
Harsha Lakkireddy
