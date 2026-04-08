# Deep Learning Lab 2 — Research Paper Implementation with Pre-trained Model

**Course:** Deep Learning
**Lab Title:** Research Paper Implementation with Pre-trained Model
**Student Name:** Harsh Kumar
**Student ID:** 202301100054
**Date of Submission:** 08-04-2026
**Group Members:** Aarya Malghe, Sanket Rath, Ayush Chandekar

---

## Objective

Implement and evaluate the MobileNetV2 architecture (proposed in the research paper "MobileNetV2: Inverted Residuals and Linear Bottlenecks") on a binary image classification task using the CIFAR-10 dataset. The assignment covers three progressive stages: custom NumPy CNN models from scratch, Keras CNN with hyperparameter tuning and optimizer comparison, and transfer learning / fine-tuning using the pre-trained MobileNetV2 model.

---

## Research Paper

| Field        | Details                                                                 |
|--------------|-------------------------------------------------------------------------|
| Title        | MobileNetV2: Inverted Residuals and Linear Bottlenecks                  |
| Authors      | Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen |
| Published    | IEEE CVPR 2018                                                          |
| Link         | https://arxiv.org/pdf/1801.04381.pdf                                    |

### Summary of Paper

MobileNetV2 is a lightweight convolutional neural network architecture designed for mobile and resource-constrained environments. Its key contributions are:

1. **Inverted Residual Blocks** — expand channels, apply depthwise convolution, then compress.
2. **Linear Bottlenecks** — preserve information by removing non-linearities at the output layer.
3. Pre-trained on ImageNet (1000 classes, 1.4 million images).
4. Achieves **72.0% Top-1 accuracy** on ImageNet with only **3.4 million parameters**.

---

## Task 1 — Dataset and Preprocessing

### Dataset

| Field          | Details                                                |
|----------------|--------------------------------------------------------|
| Paper Dataset  | ImageNet — 1000 classes, 1.4 million images            |
| Our Dataset    | CIFAR-10 binary subset — Deer (class 4) vs Horse (class 7) |
| Total Samples  | 10,000 images (8,000 training + 2,000 test)            |
| Image Size     | 32 x 32 pixels, 3 channels (RGB)                       |
| Dataset Source | https://www.cs.toronto.edu/~kriz/cifar.html            |
| Keras Load     | `tensorflow.keras.datasets.cifar10`                    |

### Preprocessing Steps

1. **Class Filtering** — Extract only Deer (label 4) and Horse (label 7) from CIFAR-10.
2. **Normalization** — Pixel values scaled from [0, 255] to [0.0, 1.0] by dividing by 255.
3. **Binary Label Conversion** — Deer mapped to 0, Horse mapped to 1.
4. **Data Quality Checks** — Verified no NaN values, no Inf values, no fully black images, and no duplicate images.
5. **Grayscale Conversion (NumPy models only)** — RGB converted to grayscale using the formula: `0.299R + 0.587G + 0.114B`.
6. **Subset Selection (NumPy models)** — Only 2000 samples used (1600 train / 400 test) due to the computational cost of pure NumPy convolution.
7. **Image Resizing (Transfer Learning)** — Images resized from 32x32 to 96x96 using `tf.image.resize` for MobileNetV2 compatibility.
8. **Train/Validation Split (Keras models)** — 80/20 split applied to the 8000 training samples.

**Label Distribution (training set):**

| Class    | Count |
|----------|-------|
| Deer (0) | 5000  |
| Horse (1)| 5000  |

---

## Task 2 — Model Implementation and Fine-tuning

### Part A: NumPy CNN Models (From Scratch)

All components built manually using NumPy without any deep learning framework:

- Conv2D forward and backward pass
- ReLU, Sigmoid activations
- MaxPool2D forward and backward
- Flatten and Dense layers
- Binary Cross Entropy loss
- He initialization for weights
- Six optimizers: SGD Momentum, Nesterov, Adagrad, RMSProp, AdaDelta, Adam, AdaMax

#### Model Architectures

| Model   | Conv Layers | Filters           | Dense Layers | Neurons   | Dropout   | Optimizer    |
|---------|-------------|-------------------|--------------|-----------|-----------|--------------|
| Model 1 | 1           | 8                 | 1            | 64        | No        | SGD Momentum |
| Model 2 | 2           | 16 -> 32          | 1            | 128       | No        | Adam         |
| Model 3 | 3           | 16 -> 32 -> 64    | 2            | 256 -> 128| No        | RMSProp      |
| Model 4 | 3           | 32 -> 64 -> 64    | 2            | 256 -> 128| Yes (0.5) | Adam         |

#### Hyperparameters (NumPy Models)

| Parameter    | Value |
|--------------|-------|
| Epochs       | 20    |
| Batch Size   | 32    |
| Learning Rate| 0.01 (SGD), 0.001 (Adam, RMSProp) |
| Activation   | ReLU (hidden), Sigmoid (output)   |
| Loss         | Binary Cross Entropy              |
| Weight Init  | He Initialization                 |
| Padding      | Same (padding=1)                  |
| Pool Size    | 2x2, stride 2                     |

---

### Part B: Keras CNN with Hyperparameter Tuning

Systematic hyperparameter search across 7 groups using Keras/TensorFlow:

| Group | Parameter Tested        | Options Tested             | Best Value |
|-------|------------------------|----------------------------|------------|
| G1    | Number of Conv Layers  | 1, 2, 3, 4                 | 3          |
| G2    | Number of Filters      | 16, 32, 64, 128            | 128 (fixed to 64 in G4+) |
| G3    | Kernel Size            | 3x3, 5x5                   | 3x3        |
| G4    | Number of Dense Layers | 1, 2, 3                    | 2          |
| G5    | Dense Neurons          | 64, 128, 256, 512          | Tested     |
| G6    | Dropout Rate           | 0.0, 0.25, 0.5, 0.75       | 0.0        |
| G7    | Final Confirmation     | Best config, 20 epochs     | Done       |

**Final Keras CNN Architecture (Best Configuration):**

```
Conv2D(64, 3x3, relu, same padding) -> MaxPool2D(2x2)
Conv2D(128, 3x3, relu, same padding) -> MaxPool2D(2x2)
Conv2D(256, 3x3, relu, same padding)
Flatten
Dense(64, relu)
Dense(32, relu)
Dense(1, sigmoid)
```

**Keras CNN Hyperparameters:**

| Parameter    | Value                                     |
|--------------|-------------------------------------------|
| Optimizer    | RMSprop (lr=0.001)                        |
| Loss         | Binary Cross Entropy                      |
| Epochs       | Up to 50 (with EarlyStopping, patience=5) |
| Batch Size   | 64                                        |
| Callbacks    | ReduceLROnPlateau (factor=0.5, patience=3), EarlyStopping (patience=5) |

---

### Part C: Optimizer Comparison (Keras)

Same architecture trained with 8 different optimizers for 20 epochs each:

| Optimizer      | Learning Rate |
|----------------|---------------|
| SGD            | 0.01          |
| SGD Momentum   | 0.01 + momentum=0.9 |
| Nesterov       | 0.01 + nesterov=True |
| Adagrad        | 0.01          |
| RMSprop        | 0.001         |
| Adadelta       | 1.0           |
| Adam           | 0.001         |
| Adamax         | 0.002         |

**Best Optimizer:** RMSprop

---

### Part D: Transfer Learning and Fine-Tuning (MobileNetV2)

**Transfer Learning Setup:**

- Base: MobileNetV2 pre-trained on ImageNet (`include_top=False`, `weights='imagenet'`)
- Input resized to 96x96 (32x32 collapses to 1x1 spatially inside MobileNetV2)
- Base model frozen; only custom head trained (82,049 trainable parameters)
- Custom head: GlobalAveragePooling2D -> Dense(64, relu) -> Dense(1, sigmoid)
- Optimizer: RMSprop (lr=0.001), up to 30 epochs with callbacks

**Fine-Tuning Setup:**

- Top 30 layers of MobileNetV2 unfrozen
- Very low learning rate (0.0001) to protect pretrained weights
- Optimizer: RMSprop (lr=0.0001), up to 20 epochs
- Callbacks: ReduceLROnPlateau (patience=2), EarlyStopping (patience=5)
- Total trainable params: 1,608,449

---

## Task 3 — Evaluation and Results

### NumPy CNN Results

| Model   | Optimizer    | Final Train Accuracy | Final Test Accuracy |
|---------|--------------|----------------------|---------------------|
| Model 1 | SGD Momentum | ~76.75%              | 76.75%              |
| Model 2 | Adam         | ~82.00%              | 82.00%              |
| Model 3 | RMSProp      | ~80.00%              | 80.00%              |
| Model 4 | Adam+Dropout | ~78.50%              | 78.50%              |

**Best NumPy Model:** Model 2 (Adam, 2 Conv layers, Test Acc: 82.00%)

---

### Final Model Comparison (All Stages)

| Model                  | Optimizer    | Parameters  | Test Accuracy |
|------------------------|--------------|-------------|---------------|
| NumPy CNN Model 1      | SGD Momentum | Scratch      | 76.75 %       |
| NumPy CNN Model 2      | Adam         | Scratch      | 82.00 %       |
| NumPy CNN Model 3      | RMSProp      | Scratch      | 80.00 %       |
| NumPy CNN Model 4      | Adam+Dropout | Scratch      | 78.50 %       |
| Keras CNN (Final)      | RMSprop      | 1,421,569    | 87.25 %       |
| Transfer Learning      | RMSprop      | 82,049       | 92.20 %       |
| Fine Tuning (MobileNetV2) | RMSprop   | 1,608,449    | 95.15 %       |

**Best Model: Fine Tuned MobileNetV2 — 95.15% Test Accuracy**

---

### Metrics (Final Model — Fine Tuned MobileNetV2)

The final model is evaluated using:

- Test Accuracy
- Test Loss
- Confusion Matrix (True Positive, True Negative, False Positive, False Negative)
- Classification Report (Precision, Recall, F1-Score for Deer and Horse)

Confusion matrix and accuracy/loss curves are plotted and displayed during execution.

---

### Comparison with Research Paper

| Metric                   | Paper (MobileNetV2 on ImageNet)         | Our Implementation (CIFAR-10 Binary)         |
|--------------------------|-----------------------------------------|----------------------------------------------|
| Dataset                  | ImageNet (1000 classes)                 | CIFAR-10 — Deer vs Horse (2 classes)         |
| Model                    | MobileNetV2                             | MobileNetV2 (pretrained on ImageNet)         |
| Training Strategy        | Trained from scratch                    | Frozen base + fine-tuned top 30 layers       |
| Parameters               | 3.4 Million                             | 3.4M base + 82K custom head                  |
| Top-1 Accuracy (paper)   | 72.0% (ImageNet, 1000 classes)          | Not applicable                               |
| Transfer Learning (ours) | Not applicable                          | 92.20%                                       |
| Fine-Tuning (ours)       | Not applicable                          | 95.15%                                       |
| CNN from Scratch (ours)  | Not applicable                          | 87.25%                                       |

---

### Graphs and Plots Generated

1. Class distribution bar chart (training set)
2. Sample images grid (8 Deer + 8 Horse)
3. Accuracy vs Epochs curves for all 4 NumPy models
4. Loss vs Epochs curves for all 4 NumPy models
5. Comparison bar chart across all 7 models
6. Accuracy progression line chart (NumPy Best -> Keras CNN -> Transfer Learning -> Fine Tuning)
7. Final model: Confusion Matrix, Train/Val Accuracy curve, Train/Val Loss curve

---

## Conclusion

1. **NumPy CNN:** Building CNNs from scratch in pure NumPy demonstrated that the Adam optimizer with 2 convolutional layers achieved the best performance (82.00%) among the 4 custom models.

2. **Keras CNN:** Systematic hyperparameter tuning identified the optimal architecture (3 Conv layers with 64->128->256 filters, 2 Dense layers, no dropout). RMSprop emerged as the best optimizer achieving 87.25% test accuracy.

3. **Transfer Learning:** MobileNetV2 pre-trained on ImageNet, applied directly on 32x32 images, underperformed because the spatial dimensions collapse inside the network. Resizing to 96x96 resolved this and achieved 92.20% with only 82,049 trainable parameters.

4. **Fine-Tuning:** Unfreezing the top 30 layers of MobileNetV2 and training with a very low learning rate (0.0001) allowed the pretrained features to adapt specifically to the Deer vs Horse task, yielding the best result of **95.15%**.

5. **Key Insight:** Transfer learning and fine-tuning significantly outperform training from scratch, even with a much smaller number of trainable parameters. However, image resolution must match the expectations of the pre-trained model for effective feature extraction.

---

## How to Run

### Install Dependencies

```
pip install -r requirements.txt
```

### Run Python Script

```
python dl_2.py
```

### Run Notebook (Recommended)

Open `DL_2.ipynb` in Jupyter Notebook or Google Colab:

```
jupyter notebook DL_2.ipynb
```

> Note: The notebook was originally developed on Google Colab. The image upload cells at the end use `google.colab.files.upload()` and will only work on Colab. All training and evaluation code runs in any standard Python environment with the required packages installed.

---

## Declaration

I, [Your Name], confirm that this assignment is my own work and has been completed in accordance with the course guidelines. All code, analysis, and documentation have been produced by me and my group members listed above. Any external sources used have been appropriately cited.

---

## File Structure

```
DL-2/
├── DL_2.ipynb          # Jupyter Notebook (Google Colab format)
├── dl_2.py             # Python script (auto-generated from notebook)
├── README.md           # This file
└── requirements.txt    # Python dependencies
```
