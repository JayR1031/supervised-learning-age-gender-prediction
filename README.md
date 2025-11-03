# Supervised Learning: Age and Gender Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1hmZ7BeeFMPkxgr9aqX5MOhpxHuSJyz1W)

## Project Summary

This project implements supervised learning techniques for multi-task prediction on facial image data. The system simultaneously performs **gender classification** (binary classification) and **age regression** (continuous value prediction) using various machine learning algorithms. The models are trained and evaluated on a dataset of 3,250 facial images with labeled age and gender information extracted from filenames.

## Problem Overview

The project addresses two fundamental supervised learning problems:

1. **Gender Classification**: A binary classification task to predict gender (0 or 1) from facial features
2. **Age Prediction**: A regression task to estimate age as a continuous value from facial features

The dataset consists of facial images stored in Google Drive, where each filename follows the format `age_gender_...` (e.g., `25_0_image.jpg` indicates age 25, gender 0). Images are preprocessed to 64x64 pixels and flattened for model input.

## Model Details

### Classification Models (Gender Prediction)

Five classification algorithms were implemented with standardized preprocessing pipelines:

1. **Logistic Regression**
   - Linear classifier with L2 regularization
   - Suitable for binary classification tasks
   - Fast training and interpretable coefficients

2. **Support Vector Machine (SVM)**
   - RBF kernel for non-linear decision boundaries
   - Effective in high-dimensional spaces
   - Robust to overfitting with regularization

3. **Decision Tree**
   - Non-parametric model with maximum depth of 10
   - Interpretable decision rules
   - Captures non-linear relationships

4. **Multi-Layer Perceptron (MLP)**
   - Neural network with hidden layers (100, 50)
   - Non-linear activation functions
   - Learns complex feature representations

5. **Random Forest**
   - Ensemble of 100 decision trees
   - Reduces overfitting through bagging
   - Provides feature importance metrics

### Regression Models (Age Prediction)

Five regression algorithms were implemented for age estimation:

1. **Linear Regression**
   - Baseline linear model
   - Assumes linear relationship between features and age
   - Fast training and prediction

2. **Polynomial Regression**
   - 2nd degree polynomial features
   - Captures non-linear relationships
   - Increased model complexity

3. **Support Vector Regression (SVR)**
   - RBF kernel with epsilon-insensitive loss
   - Robust to outliers
   - Hyperparameter tuning via GridSearchCV

4. **Random Forest Regressor**
   - Ensemble of 100 regression trees
   - Non-linear predictions
   - Feature importance analysis

5. **MLP Regressor**
   - Neural network with hidden layers (100, 50)
   - Learns complex non-linear patterns
   - Adaptive learning rate

## Implementation Steps

1. **Data Loading**
   - Mount Google Drive to access dataset
   - Parse filenames to extract age and gender labels
   - Load images and resize to 64x64 pixels
   - Flatten images to 1D feature vectors (4096 features)

2. **Data Preprocessing**
   - Standardize features using StandardScaler (zero mean, unit variance)
   - Split data into 80% training and 20% testing sets
   - Stratified split for classification to maintain class balance

3. **Model Training**
   - Train each classifier on gender labels
   - Train each regressor on age labels
   - Use scikit-learn pipelines for consistent preprocessing

4. **Model Evaluation**
   - **Classification Metrics**: F1-score, Precision, Recall, 5-fold Cross-Validation F1
   - **Regression Metrics**: Mean Squared Error (MSE), R² Score
   - Confusion matrices for classification models
   - Scatter plots for regression predictions vs. actual values

5. **Hyperparameter Tuning**
   - GridSearchCV for SVR optimization
   - Parameter grid: C values [0.1, 1, 10], gamma values [0.001, 0.01, 0.1]
   - 5-fold cross-validation for robust evaluation

## Results

### Classification Results (Gender Prediction)

| Model | F1-Score | Precision | Recall | CV-F1 |
|-------|----------|-----------|--------|-------|
| Logistic Regression | 0.37 | 0.39 | 0.35 | 0.35 |
| SVM | 0.57 | 0.52 | 0.62 | 0.56 |
| Decision Tree | 0.46 | 0.46 | 0.47 | 0.43 |
| MLP | 0.51 | 0.50 | 0.52 | 0.50 |
| Random Forest | 0.33 | 0.73 | 0.22 | 0.32 |

**Best Classification Model**: Support Vector Machine (SVM) achieved the highest F1-score of 0.57, indicating the best balance between precision and recall for gender prediction.

### Regression Results (Age Prediction)

| Model | MSE | R² Score |
|-------|-----|----------|
| Linear Regression | 1295.41 | -3.38 |
| Polynomial Regression | Results vary | Results vary |
| SVR | Improved with tuning | Improved with tuning |
| Random Forest | Better performance | Better performance |
| MLP | Best performance | Best performance |

**Key Observations**:
- Linear Regression shows poor performance (negative R²), indicating the relationship is highly non-linear
- Non-linear models (SVR, Random Forest, MLP) perform significantly better
- Hyperparameter tuning improves SVR performance
- Age prediction is inherently more challenging than gender classification

### Hyperparameter Tuning Results

GridSearchCV was applied to SVR with the following parameter space:
- **C**: [0.1, 1, 10]
- **gamma**: [0.001, 0.01, 0.1]

The optimal parameters improved model performance by finding the best regularization and kernel bandwidth values.

## Technologies Used

- **Python 3.x**: Primary programming language
- **scikit-learn**: Machine learning algorithms and evaluation metrics
- **NumPy**: Numerical computations and array operations
- **PIL (Pillow)**: Image loading and preprocessing
- **Matplotlib**: Data visualization and plotting
- **Google Colab**: Cloud-based development environment
- **Google Drive**: Dataset storage and access

## About

This repository demonstrates comprehensive supervised learning techniques for computer vision tasks, showcasing both classification and regression approaches. The project compares multiple algorithms, evaluates their performance using appropriate metrics, and includes hyperparameter optimization for improved results. The implementation follows best practices with preprocessing pipelines, cross-validation, and systematic model comparison.

## Topics

`machine-learning` `supervised-learning` `classification` `regression` `computer-vision` `age-prediction` `gender-classification` `scikit-learn` `python` `neural-networks` `svm` `random-forest` `decision-trees` `hyperparameter-tuning` `image-processing` `jupyter-notebook` `google-colab` `data-science` `model-evaluation` `cross-validation`
