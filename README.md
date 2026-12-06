<div align="center">

# 🔍 Financial Transaction Fraud Detection

### Machine Learning | Imbalanced Classification | XGBoost | Streamlit

A machine learning project that identifies potentially fraudulent financial transactions using the PaySim synthetic mobile-money transaction dataset.

<br>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-189B64?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

**[Explore the Repository](#-project-structure) · [Model Results](#-model-performance) · [Run the Application](#-run-the-application)**

</div>

---

## 📌 1. Project Overview

Financial fraud detection is an important application of machine learning in the financial services industry.

Traditional transaction monitoring systems often struggle to identify suspicious activities because fraudulent transactions represent only a very small proportion of total transactions.

This project develops a machine learning-based classification system to distinguish between:

- **Legitimate Transactions (0)**
- **Fraudulent Transactions (1)**

The project explores multiple classification algorithms, addresses severe class imbalance, evaluates model performance using different validation strategies, and integrates the selected model into an interactive Streamlit application.

### 🎯 Project Objectives

- Explore and understand financial transaction data.
- Identify patterns associated with fraudulent transactions.
- Perform data preprocessing and feature engineering.
- Handle highly imbalanced classification data.
- Train and compare multiple machine learning algorithms.
- Evaluate model generalisation using chronological validation.
- Develop an interactive fraud detection application.

---

## 🏗️ 2. Project Architecture

The project follows a machine learning workflow from raw data to an interactive prediction application.

```mermaid
flowchart TD
    A["PaySim Dataset"] --> B["Exploratory Data Analysis"]
    B --> C["Data Preprocessing"]
    C --> D["Feature Engineering"]
    D --> E["Train-Test Split"]
    E --> F["Model Training"]
    F --> G["Model Evaluation"]
    G --> H["Chronological Validation"]
    H --> I["XGBoost Model"]
    I --> J["Model Serialization"]
    J --> K["Joblib"]
    K --> L["Streamlit Application"]
    L --> M["Fraud Prediction"]
```

### Workflow

| Stage | Description |
|---|---|
| Data Collection | Load the PaySim dataset |
| EDA | Explore transaction patterns and fraud distribution |
| Preprocessing | Select relevant features and encode categorical variables |
| Feature Engineering | Derive transaction hour from the step column |
| Model Training | Train four classification approaches |
| Evaluation | Compare precision, recall and F1-score |
| Validation | Test models on later transaction periods |
| Deployment | Integrate XGBoost with Streamlit |

---

## 📊 3. Dataset Information

**Dataset:** AMLGraphX-PaySim

**Source:** [Hugging Face – LordNR/AMLGraphX-Paysim](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim)

The project uses the PaySim synthetic mobile-money transaction dataset.

### Dataset Statistics

| Property | Value |
|---|---:|
| Total Transactions | 6,362,620 |
| Total Features | 11 |
| Legitimate Transactions | 6,354,407 |
| Fraudulent Transactions | 8,213 |
| Fraud Percentage | 0.129% |
| Legitimate Percentage | 99.871% |

### Transaction Types

The dataset contains five transaction categories:

- CASH_IN
- CASH_OUT
- DEBIT
- PAYMENT
- TRANSFER

### Target Variable

The target column is `isFraud`.

| Value | Meaning |
|---|---|
| 0 | Legitimate transaction |
| 1 | Fraudulent transaction |

### Class Distribution

Fraudulent transactions represent approximately 0.13% of the dataset.

This creates a severe class imbalance, making accuracy alone an unsuitable measure of model performance.

---

## 🔎 4. Exploratory Data Analysis

The following areas were investigated:

- Dataset dimensions and data types.
- Missing values and duplicate records.
- Fraudulent versus legitimate transaction distribution.
- Transaction type distribution.
- Fraud percentage across transaction types.
- Transaction amount distribution.
- Transaction amount comparison by fraud class.
- Balance-related patterns.

### Key Findings

1. Fraudulent transactions represent a very small proportion of all transactions.
2. Fraud cases in this dataset occur in CASH_OUT and TRANSFER transactions.
3. Fraudulent transactions have a substantially higher average transaction amount than legitimate transactions.
4. Transaction type and amount provide useful information for classification.
5. The severe class imbalance requires evaluation beyond accuracy.

---

## ⚙️ 5. Data Preprocessing & Feature Engineering

The following preprocessing operations were performed.

### Feature Selection

The following features were selected for the initial modelling experiments:

- `step`
- `type`
- `amount`
- `isFraud`

Raw transaction identifiers and the existing fraud flag were excluded from the initial feature set.

### Feature Engineering

A new feature called `hour` was derived from the transaction step.

```python
df_model["hour"] = df_model["step"] % 24
```

This represents the transaction's position within a repeating 24-step cycle.

### Categorical Encoding

One-hot encoding was applied to the transaction type column.

```python
df_model = pd.get_dummies(
    df_model,
    columns=["type"],
    dtype=int
)
```

### Final Model Features

The model uses eight input features:

| Feature | Description |
|---|---|
| step | Transaction time step |
| amount | Transaction amount |
| hour | Derived time-cycle feature |
| type_CASH_IN | CASH_IN indicator |
| type_CASH_OUT | CASH_OUT indicator |
| type_DEBIT | DEBIT indicator |
| type_PAYMENT | PAYMENT indicator |
| type_TRANSFER | TRANSFER indicator |

**Target:** `isFraud`

---

## 🤖 6. Machine Learning Models

Four classification approaches were investigated.

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Baseline classification model |
| Balanced Logistic Regression | Investigate class weighting |
| Random Forest | Ensemble-based classification |
| XGBoost | Gradient-boosted tree classification |

### Handling Class Imbalance

The dataset contains significantly fewer fraudulent transactions than legitimate transactions.

`class_weight="balanced"` was used in the balanced Logistic Regression and Random Forest experiments.

This increases the relative importance of the minority class during model training.

---

## 📈 7. Model Performance

Because the dataset is highly imbalanced, model evaluation focuses on fraud-class precision, recall and F1-score.

### Experiment 1: Random Train-Test Split

The initial models were evaluated using a stratified random 80:20 split.

| Model | Fraud Precision | Fraud Recall | Fraud F1-score |
|---|---:|---:|---:|
| Logistic Regression | 8% | 0.24% | 0.48% |
| Balanced Logistic Regression | 0.61% | 85.5% | 1.2% |
| Random Forest | 74% | 45.3% | 56% |
| XGBoost | 86% | 35.1% | 50% |

**Observation:**

Random Forest achieved the highest fraud-class F1-score in the initial random-split experiments, while XGBoost achieved higher precision.

Balanced Logistic Regression achieved high recall but produced a very large number of false positives.

### Experiment 2: Chronological Validation

A chronological split was subsequently introduced to evaluate performance on later transactions.

| Dataset | Step Range | Transactions |
|---|---|---:|
| Training | 1–594 | 6,239,040 |
| Testing | 595–743 | 123,580 |

The test dataset contained 1,654 fraudulent transactions.

This approach provides a more realistic evaluation scenario than randomly distributing transactions across training and testing sets.

### Chronological Model Comparison

| Model | Fraud Precision | Fraud Recall | Fraud F1-score |
|---|---:|---:|---:|
| Random Forest | 85% | 20.8% | 33% |
| XGBoost | 75% | 27.4% | 40% |

### Confusion Matrix: Random Forest

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 121,866 | 60 |
| Actual Fraud | 1,310 | 344 |

### Confusion Matrix: XGBoost

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 121,775 | 151 |
| Actual Fraud | 1,201 | 453 |

### Model Selection

XGBoost was selected as the leading candidate for the Streamlit application because it achieved a higher fraud-class F1-score and recall in chronological validation.

However, its recall was approximately 27.4%, meaning it detected only 453 of the 1,654 fraudulent transactions in the test set.

This limitation is important and should not be overlooked.

---

## 🖥️ 8. Streamlit Application

An interactive web application was developed using Streamlit.

The application allows users to enter:

- Transaction amount.
- Transaction step.
- Transaction type.

The trained XGBoost model processes the inputs and returns a classification.

### Application Workflow

```mermaid
flowchart TD
    A["User Opens Application"] --> B["Enter Transaction Details"]
    B --> C["Select Transaction Type"]
    C --> D["Feature Transformation"]
    D --> E["Load Trained XGBoost Model"]
    E --> F["Generate Prediction"]
    F --> G{"Prediction"}
    G -->|0| H["Legitimate Transaction"]
    G -->|1| I["Potential Fraud Detected"]
```

### Application Preview

<!-- Add a screenshot of your running Streamlit application here -->

![Streamlit Application Preview](images/streamlit-preview.png)

*Replace this image path with an actual application screenshot after adding it to the repository.*

---

## 💻 9. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Preprocessing and model evaluation |
| XGBoost | Gradient boosting classifier |
| Hugging Face Datasets | Dataset loading |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Jupyter Notebook | Development environment |
| GitHub | Version control and project hosting |

---

## 📁 10. Project Structure

```text
Financial-Fraud-Detection/
│
├── Fraud_Detection.ipynb
│
├── app.py
│
├── fraud_detection_model.pkl
│
├── requirements.txt
│
├── README.md
│
└── images/
    └── streamlit-preview.png
```

---

## 🚀 11. Run the Application

### Prerequisites

- Python 3.x
- pip
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Financial-Transaction-Fraud-Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Financial-Transaction-Fraud-Detection
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Launch Streamlit

```bash
streamlit run app.py
```

### Step 5: Open the Application

Visit:

```text
http://localhost:8501
```

---

## ⚠️ 12. Limitations

This project has several limitations that should be considered when interpreting its results.

**1. Synthetic Dataset**

PaySim is a synthetic transaction dataset. Model performance on this dataset does not establish performance on real-world banking transactions.

**2. Class Imbalance**

Fraudulent transactions represent approximately 0.13% of the complete dataset.

**3. Chronological Performance**

The chronological evaluation showed lower fraud recall than the initial random-split experiments.

**4. Feature Limitations**

The model uses a limited set of transaction features. Additional behavioural and historical transaction information could potentially improve detection.

**5. Model Generalisation**

Further validation on independent real-world transaction data would be required before considering practical deployment.

**6. Demonstration Application**

The Streamlit interface is an educational demonstration. It should not be used to make actual financial or banking decisions.

---

## 🔮 13. Future Improvements

Potential improvements include:

- Further feature engineering using transaction history.
- Probability-based fraud risk scoring.
- Decision threshold optimisation.
- Improved model evaluation on additional datasets.
- Model monitoring and drift detection.
- Enhanced Streamlit interface and visual reporting.
- More robust preprocessing and prediction pipelines.

---

## 👨‍💻 14. Author

**Om Shete**

MSc Artificial Intelligence & Data Science

Interested in Machine Learning, Data Science and Data Engineering.

[GitHub Profile](https://github.com/omshete)

---

## ⭐ 15. Acknowledgements

- [PaySim Dataset](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim)
- [Scikit-learn](https://scikit-learn.org/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [Streamlit](https://streamlit.io/)

---

<div align="center">

### Built with Python, Machine Learning and Streamlit.

**If you find this project interesting, consider giving the repository a ⭐**

</div>
