# 💳 Credit Card Fraud Detection Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning.

A Random Forest Classifier is implemented to distinguish between legitimate and fraudulent transactions using transaction-related features.

The project includes Exploratory Data Analysis (EDA), data visualization, model training, and performance evaluation.

## 🎯 Objectives

- Analyze credit card transaction data.
- Identify patterns in fraudulent transactions.
- Understand the class imbalance problem.
- Visualize relationships between transaction features.
- Train a Random Forest classification model.
- Evaluate model performance using classification metrics.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Jupyter Notebook | Development environment |

## 📂 Dataset Information

The dataset contains 284,807 credit card transactions with 31 columns.

| Feature | Description |
|---|---|
| Time | Time elapsed between transactions |
| V1–V28 | Anonymized transaction features |
| Amount | Transaction amount |
| Class | Target variable |

**Target Variable:**
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

### Dataset Distribution

| Transaction Type | Count |
|---|---:|
| Legitimate | 284,315 |
| Fraudulent | 492 |
| Total | 284,807 |

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.173% of all transactions.

## 🔍 Exploratory Data Analysis (EDA)

The following analysis was performed:

- Dataset inspection using Pandas.
- Statistical summary using `describe()`.
- Separation of fraudulent and legitimate transactions.
- Transaction amount analysis.
- Correlation matrix visualization using Seaborn.

## ⚙️ Machine Learning Workflow

1. Import required Python libraries.
2. Load the credit card transaction dataset.
3. Perform exploratory data analysis.
4. Analyze fraudulent and legitimate transactions.
5. Separate independent and dependent variables.
6. Split the dataset into training and testing sets (80:20).
7. Train a Random Forest Classifier.
8. Generate predictions on the test dataset.
9. Evaluate model performance.

## 🤖 Machine Learning Algorithm

### Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to perform classification.

In this project:
- Input: 30 transaction features.
- Output: Fraudulent or legitimate transaction.
- Algorithm: Random Forest Classifier.
- Training data: 80%.
- Testing data: 20%.

## 📊 Model Performance

The Random Forest model achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.96% |
| Precision | 96.20% |
| Recall | 77.55% |
| F1-Score | 85.88% |
| Matthews Correlation Coefficient | 86.35% |

### Understanding the Results

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** How many predicted fraud transactions were actually fraudulent.
- **Recall:** How many actual fraud transactions were detected.
- **F1-Score:** Balance between precision and recall.
- **MCC:** A balanced measure of classification performance.

### Confusion Matrix

The project also visualizes the confusion matrix using Seaborn to examine correct and incorrect classifications.

## 📈 Visualizations

The notebook includes:

- Correlation heatmap.
- Fraudulent transaction amount statistics.
- Legitimate transaction amount statistics.
- Confusion matrix.

## 🚀 How to Run This Project

### 1. Clone the repository

```bash
git clone https://github.com/sohilsiddiqui840-sudo/Credit-Card-Fraud-Detection.git
```

### 2. Navigate to the project

```bash
cd Credit-Card-Fraud-Detection
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Download the dataset

Download the credit card fraud dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` in the project directory.

### 5. Open Jupyter Notebook

```bash
jupyter notebook
```

Open `froud.ipynb` and execute the cells.

## 🔮 Future Improvements

- Apply SMOTE to address class imbalance.
- Compare Random Forest with Logistic Regression and XGBoost.
- Use stratified train-test splitting.
- Perform hyperparameter tuning.
- Improve fraud detection recall.
- Build an interactive Streamlit dashboard.
- Develop a prediction interface for new transactions.

## 👨‍💻 Author

**Sohil Khan**

GitHub: [sohilsiddiqui840-sudo](https://github.com/sohilsiddiqui840-sudo)

Project Repository: [Credit Card Fraud Detection](https://github.com/sohilsiddiqui840-sudo/Credit-Card-Fraud-Detection)

## 🌐 Live Project Demo

Explore the interactive Credit Card Fraud Detection dashboard:

🚀 [Launch Live Dashboard](https://credit-card-fraud-detection-wsrenkod2japyzrd3un8vc.streamlit.app/)

---

⭐ If you find this project useful, consider giving the repository a star!
