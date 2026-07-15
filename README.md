# 🦷 Oral Disease Detection System

Deep Learning based oral disease classification using Computer Vision and Transfer Learning.

---

## 📌 Project Overview

This project aims to automatically classify oral diseases from dental images using Deep Learning models.

Three different models were developed and compared:

- Custom CNN
- MobileNetV2
- EfficientNetB0

The final deployed model is **EfficientNetB0**, which achieved the best performance on the independent test dataset.

---

## 📂 Dataset

The dataset contains **12,320** oral images belonging to six different classes.

| Class | Images |
|--------|-------:|
| Calculus | 1296 |
| Data caries | 2601 |
| Gingivitis | 2349 |
| Mouth Ulcer | 2806 |
| Tooth Discoloration | 2017 |
| Hypodontia | 1251 |

Total Images: **12,320**

---

## 📊 Dataset Split

| Split | Images |
|--------|-------:|
| Training | 8621 |
| Validation | 1845 |
| Testing | 1854 |

---

## 🔬 Exploratory Data Analysis (EDA)

The following analyses were performed:

- Dataset statistics
- Class distribution
- Dataset split visualization
- Sample images from each class
- Data augmentation visualization
- Dataset split heatmap

---

## 🧠 Deep Learning Models

Three models were trained and evaluated.

### 1. Custom CNN

A CNN model built from scratch using TensorFlow/Keras.

---

### 2. MobileNetV2

Transfer Learning using ImageNet pretrained weights.

---

### 3. EfficientNetB0

Transfer Learning using ImageNet pretrained weights.

This model achieved the highest accuracy and was selected for deployment.

---

## 📈 Model Comparison

| Model | Test Accuracy | Test Loss |
|--------|--------------:|----------:|
| Custom CNN | 76.75% | 0.5897 |
| MobileNetV2 | 79.34% | 0.5374 |
| EfficientNetB0 | **89.00%** | **0.2661** |

---

## 🖥️ Application

A Gradio web application was developed to allow users to:

- Upload an oral image
- Predict the disease
- Display confidence scores
- Show disease probabilities
- Provide a disease description
- Display medical recommendations

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- EfficientNetB0
- MobileNetV2
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow
- Gradio

---

## 📁 Project Structure

```
Oral_Disease_Project
│
├── dataset/
├── dataset_split/
│
├── EDA/
│   ├── dataset_info.py
│   ├── dataset_split_info.py
│   ├── class_distribution_after_split.py
│   ├── data_augmentation.py
│   ├── heatmap.py
│   └── show_samples.py
│
├── train_custom_cnn.py
├── train_mobilenetv2.py
├── train_efficientnetb0.py
│
├── evaluate_custom_cnn.py
├── evaluate_mobilenetv2.py
├── evaluate_efficientnetb0.py
│
├── compare_models.py
├── app.py
│
├── custom_cnn.keras
├── mobilenetv2.keras
├── efficientnetb0.keras
│
└── README.md
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/YourUsername/Oral_Disease_Detection.git
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

---

## 📷 Results

The EfficientNetB0 model achieved:

- **Test Accuracy:** 89.00%
- **Test Loss:** 0.2661

---

## 👨‍💻 Author

Department of Communications and Electronics Engineering

Deep Learning Project