# Breast Cancer Diagnostic Pipeline (PyTorch)

This project implements a complete machine learning workflow to predict whether a breast tumor is **Malignant** or **Benign** based on cell nucleus measurements. It uses a custom PyTorch pipeline that handles feature scaling, training, and model persistence.
live on : https://pytorch-breast-cancer-predictor.onrender.com


docker : https://hub.docker.com/repository/docker/mohdmusheer/pytorch-breast-cancer-predictor/general
## 🚀 Key Features
* **Custom TorchPipeline Class:** Wraps training, scaling, and inference into a single modular object.
* **OOP Design:** Separate `MyModel` and `Predictor` classes for clean deployment.
* **Standardization:** Integrated `StandardScaler` to ensure features are normalized before reaching the neural network.
* **98%+ Accuracy:** Optimized using the Adam optimizer and Binary Cross-Entropy with Logits.

---

## 📂 Project Structure
* `bressdata.csv`: The Wisconsin Breast Cancer dataset.
* `model_training.ipynb`: Notebook containing the full training pipeline.
* `breast_cancer_pipeline.pth`: The saved checkpoint containing model weights and the fitted scaler.

---

## 🛠️ How to Load and Use

To use the trained model for new predictions without retraining, follow these steps:

### 1. Requirements
```bash
pip install torch scikit-learn pandas