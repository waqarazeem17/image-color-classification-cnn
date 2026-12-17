# Image Color Classification with CNN

A deep learning image classifier that predicts the dominant color of an image —
**Blue**, **Yellow**, or **Purple** — using a custom Convolutional Neural Network
built with **TensorFlow / Keras**.

## Overview

The project demonstrates a complete, from-scratch computer vision workflow:
dataset loading, augmentation, model design, training, evaluation and inference.

### Pipeline

1. **Dataset** – images organised in class folders (`Blue`, `Yellow`, `Purple`),
   loaded with OpenCV, converted to RGB, resized to 256×256 and normalised
   (120 images in the recorded run).
2. **Stratified split** – 80% train / 10% validation / 10% test.
3. **Data augmentation** (`ImageDataGenerator`) – rotation, width/height shift,
   shear, zoom and horizontal flips to improve generalisation on a small dataset.
4. **Model** – Sequential CNN:

   | Layer | Details |
   |---|---|
   | Conv2D | 32 filters, 3×3, ReLU |
   | MaxPooling2D | 2×2 |
   | Conv2D | 64 filters, 3×3, ReLU |
   | MaxPooling2D | 2×2 |
   | Conv2D | 128 filters, 3×3, ReLU |
   | MaxPooling2D | 2×2 |
   | Flatten + Dropout | 0.5 |
   | Dense | 128 units, ReLU |
   | Dense (output) | 3 units, softmax |

5. **Training** – Adam optimiser, categorical cross-entropy, 10 epochs.
6. **Evaluation** – accuracy/loss curves, classification report and confusion
   matrix (heatmap).
7. **Inference** – `predict_color(image_path)` function returning the predicted
   color with per-class confidence scores.

## Results

| Metric | Value |
|---|---|
| Test accuracy | 100.00% (12 test images) |
| Precision / Recall / F1 (all classes) | 1.00 |

> The dataset is small, so the perfect score should be read as proof of the
> working pipeline rather than a benchmark. More data is recommended for
> production use.

## Repository structure

```
image-color-classification-cnn/
└── color_classification_cnn.ipynb   # dataset → CNN → training → evaluation → prediction
```

## Getting started

1. Prepare a dataset folder with sub-folders named `Blue`, `Yellow` and `Purple`
   containing the images.
2. Update `dataset_path` in the notebook to your local path.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook. To classify a new image, update the path in the final
   `predict_color(...)` call.

## Tech stack

Python · TensorFlow / Keras · NumPy · OpenCV · scikit-learn · Matplotlib · Seaborn

## Author

**M. Waqar Azeem** — [@waqarazeem17](https://github.com/waqarazeem17)
