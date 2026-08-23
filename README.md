# 🧠 Brain Cancer & Abnormality Detection from MRI Scans

This repository contains a production-ready web application and deep learning pipeline designed to assist in detecting brain tumors and tissue abnormalities from axial brain MRI scans using **TensorFlow/Keras** and **Streamlit**.

---

## 🎯 Project Overview & Objective
Brain tumors are critical health conditions that require fast and accurate diagnostic confirmation. Manual review of brain MRI scans by radiologists is time-consuming and prone to human exhaustion. 

The objective of this project is to construct a deep learning-based decision support system that classifies brain MRI slices into two categories:
1. **Healthy**: Slices showing no structural abnormalities.
2. **Abnormal (Tumor Detected)**: Slices containing visible tumor structures (glioma, meningioma, pituitary, etc.).

We utilize a transfer learning approach leveraging a pre-trained **ResNet50** network, optimized through feature extraction and gradual fine-tuning.

---

## 📊 Dataset & Development Progression
The model was trained on the [Brain Cancer Detection MRI Images dataset](https://www.kaggle.com/datasets/hamzahabib47/brain-cancer-detection-mri-images) consisting of:
* **Tumor Images (Abnormal)**: 392 scans
* **Healthy Images**: 408 scans
* **Total**: 800 scans (Split into 64% Training, 16% Validation, and 20% Test sets, stratified by class balance).

### 🚀 Methodology Progression
The model development advanced through three distinct phases:

| Phase | Description | Key Performance Metrics |
| :--- | :--- | :--- |
| **Phase 1: Baseline CNN** | Built a custom Convolutional Neural Network from scratch with standard Conv-Pool blocks and Dense heads. | **Accuracy**: ~87%<br>**ROC-AUC**: 0.9345 |
| **Phase 2: Feature Extraction** | Loaded pre-trained **ResNet50** weights on ImageNet, keeping the base frozen and training custom dense heads. | **Accuracy**: ~94%<br>**ROC-AUC**: 0.9912 |
| **Phase 3: Fine-Tuning** | Unfroze the final convolutional block of ResNet50 and trained with a low learning rate ($10^{-5}$) to adjust deep features. | **Accuracy**: **~96%**<br>**ROC-AUC**: **0.9884** |

---

## 📁 Repository Structure
```directory
Brain_cancer_detection/
│
├── sample_images/               # Programmatically generated axial MRI slices for testing
│   ├── healthy_sample.jpg       # Normal brain tissue sample slice
│   └── tumor_sample.jpg         # Brain tissue slice containing simulated tumor lesion
│
├── weights/                     # Folder containing trained model serialization
│   └── the_best_model3.keras    # Final fine-tuned ResNet50 model weights
│
├── app.py                       # Main Streamlit web dashboard application
├── utils.py                     # Image preprocessing and model inference functions
├── generate_samples.py          # Script to generate synthetic testing MRI scans
├── requirements.txt             # Project library dependencies
└── Brain_Cancer_Detection.ipynb # Original training and evaluation notebook
```

---

## ⚙️ Environment Setup & Installation

Follow these steps to set up the environment and run the web application locally.

### Prerequisites
* Python 3.9 to 3.13
* PIP package manager

### 1. Clone or Open the Workspace
Navigate to the directory in your terminal:
```bash
cd Brain_cancer_detection
```

### 2. Install Dependencies
Install all required libraries using the package manager:
```bash
pip install -r requirements.txt
```

### 3. Generate Sample Testing Scans (Optional)
To test the application immediately without downloading actual medical scans, generate the synthetic healthy and abnormal slices:
```bash
python generate_samples.py
```
This will create a `sample_images/` folder with two test files.

### 4. Run the Streamlit Application
Start the local server and web application:
```bash
streamlit run app.py
```

Streamlit will launch a local server and automatically open the application in your default browser at `http://localhost:8501`.

---

## 🧠 Technical Architecture Details

### Image Preprocessing
Images are loaded and normalized before being passed to the model. The steps in `utils.py` consist of:
1. Resizing the image to exactly `(224, 224)` pixels.
2. Converting the image to a 3-channel RGB array.
3. Applying `preprocess_input` from `tensorflow.keras.applications.resnet50`. This converts the input array from RGB to BGR and subtracts the ImageNet mean pixel values `[103.939, 116.779, 123.68]`.

### Model Output Mapping
The model outputs a raw probability $p$ between `0.0` and `1.0` representing class 1 (`'healthy'`):
* **Class 0 (Abnormal)**: Predicted when $p < 0.5$. The prediction confidence is $(1 - p) \times 100\%$.
* **Class 1 (Healthy)**: Predicted when $p \ge 0.5$. The prediction confidence is $p \times 100\%$.

---

## ⚖️ Clinical Disclaimer
This software is developed solely for educational and academic research demonstration purposes. It is not an FDA-approved clinical diagnostic device and must not be used to replace professional medical opinions, readings, or diagnostic processes conducted by certified medical practitioners.
