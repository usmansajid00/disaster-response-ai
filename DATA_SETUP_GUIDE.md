# Project Execution Guide

## Overview

This document outlines the steps to set up the environment and execute the Disaster Response Intelligence System (DRIS) training pipeline using your local dataset.

## 1. Data Placement

You have provided the `train.csv` and `test.csv` files. You must place them in the correct directory for the script to find them.

1.  Navigate to the project folder `disaster-response-ai`.
2.  Open the `data/` folder.
3.  **Paste** your `train.csv` and `test.csv` files here.
4.  Ensure the file structure looks like this:
    ```text
    disaster-response-ai/
    ├── data/
    │   ├── train.csv      <-- Your file
    │   └── test.csv       <-- Your file
    ├── src/
    ├── train.py
    └── requirements.txt
    ```

## 2. Environment Setup

Before running the code, install the required Python libraries to avoid `ModuleNotFoundError`.

1.  Open your terminal or command prompt in the project folder.
2.  Run the following command:
    ```bash
    pip install -r requirements.txt
    ```
    _This installs Scikit-Learn, Pandas, NLTK, and Joblib._

## 3. How to Run the Training Pipeline

Once the data is in place and libraries are installed, you can start the training process.

1.  Run the training script:
    ```bash
    python train.py
    ```

### What happens next?

The script will perform the following automated steps:

1.  **Ingestion:** It loads `data/train.csv`.
2.  **Preprocessing:** It cleans the text (removes URLs, special characters) and applies Lemmatization.
3.  **Feature Extraction:** It calculates TF-IDF vectors and Meta-Features (word counts, hashtag density) in parallel.
4.  **Optimization:** It runs a **GridSearch** to find the best hyperparameters for the Gradient Boosting Classifier.
5.  **Evaluation:** It prints a Classification Report (Precision, Recall, F1-Score) to the terminal.
6.  **Serialization:** It saves the final trained model as `dris_model_v1.pkl` in your main folder.

## 4. Troubleshooting

- **Error: `FileNotFoundError`**
  - _Solution:_ Double-check that `train.csv` is inside the `data/` folder and not in the main folder.
- **Error: `NLTK LookupError`**
  - _Solution:_ The script tries to download NLTK data automatically. If it fails, run python and type:
    ```python
    import nltk
    nltk.download('stopwords')
    nltk.download('wordnet')
    ```
