<div align="center">

# 🔍 Financial Transaction Fraud Detection

### Detecting suspicious mobile-money transactions with Machine Learning

<p>
  <a href="https://financial-transaction-fraud-detection-ml.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Open_App-FF4B4B?style=for-the-badge" alt="Live Demo">
  </a>
  <a href="https://github.com/omshete12/Financial-Transaction-Fraud-Detection">
    <img src="https://img.shields.io/badge/GitHub-View_Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository">
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-Classifier-189B64?style=flat-square" alt="XGBoost">
  <img src="https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Deployed-success?style=flat-square" alt="Deployed">
</p>

**An end-to-end machine learning project** exploring imbalanced classification, transaction-pattern analysis, chronological validation, and an interactive fraud-prediction application.

</div>

---

## 🧭 Project at a glance

| | |
|---|---|
| **Problem** | Identify potentially fraudulent financial transactions |
| **Dataset** | Synthetic PaySim mobile-money transactions |
| **Rows analysed** | 6,362,620 |
| **Fraud cases** | 8,213 (approximately 0.129%) |
| **Selected model** | XGBoost |
| **Evaluation approach** | Stratified random split + chronological validation |
| **Interface** | Streamlit web application |
| **Deployment** | Streamlit Community Cloud |

> **Try the application:** [Open the live fraud detection app](https://financial-transaction-fraud-detection-ml.streamlit.app/)  
> **Explore the code:** [View the GitHub repository](https://github.com/omshete12/Financial-Transaction-Fraud-Detection)

---

## 📌 1. Problem statement

Financial transaction fraud detection is a binary classification problem in which a model attempts to distinguish legitimate transactions from fraudulent ones.

A central challenge is **class imbalance**: fraudulent transactions make up only a tiny fraction of the dataset. A model can achieve high overall accuracy while failing to identify most fraud cases. Therefore, this project evaluates fraud-class **precision, recall, and F1-score**, rather than relying on accuracy alone.

### Project objectives

- Explore transaction-level data and identify patterns associated with fraud.
- Prepare features for machine learning.
- Investigate the effect of severe class imbalance.
- Train and compare multiple classification approaches.
- Evaluate performance using both random and chronological validation.
- Package the selected model in an interactive Streamlit application.

---

## 🏗️ 2. End-to-end workflow

```mermaid
flowchart TD
    A["PaySim dataset"] --> B["Exploratory data analysis"]
    B --> C["Feature selection and preprocessing"]
    C --> D["Feature engineering"]
    D --> E["Model training"]
    E --> F["Random-split evaluation"]
    F --> G["Chronological validation"]
    G --> H["Select XGBoost candidate"]
    H --> I["Save model with Joblib"]
    I --> J["Streamlit application"]
    J --> K["Transaction input and prediction"]
```

### Workflow summary

| Stage | Work performed |
|---|---|
| Data loading | Loaded the dataset from Hugging Face |
| EDA | Inspected class distribution, transaction types, amounts, and balance patterns |
| Preprocessing | Selected modelling columns and encoded transaction type |
| Feature engineering | Derived a repeating 24-step cycle feature from `step` |
| Modelling | Compared Logistic Regression, balanced Logistic Regression, Random Forest, and XGBoost |
| Evaluation | Examined precision, recall, F1-score, and confusion matrices |
| Validation | Tested on later transaction steps |
| Application | Integrated the saved XGBoost model into Streamlit |

---

## 📊 3. Dataset

**Dataset:** [AMLGraphX-PaySim on Hugging Face](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim)

The dataset contains synthetic mobile-money transactions. It is useful for experimentation and learning, but it is not a substitute for real banking transaction data.

### Dataset profile

| Metric | Value |
|---|---:|
| Total transactions | **6,362,620** |
| Original columns | 11 |
| Legitimate transactions | 6,354,407 |
| Fraudulent transactions | 8,213 |
| Legitimate share | 99.871% |
| Fraud share | **0.129%** |

### Class distribution

```mermaid
pie showData
    title Transaction class distribution
    "Legitimate — 99.871%" : 6354407
    "Fraud — 0.129%" : 8213
```

### Transaction categories

- `CASH_IN`
- `CASH_OUT`
- `DEBIT`
- `PAYMENT`
- `TRANSFER`

### EDA observations

- Fraud represents approximately 0.13% of all records.
- Fraud cases in this dataset occur in `CASH_OUT` and `TRANSFER` transactions.
- Fraudulent transactions have a higher average transaction amount than legitimate transactions.
- The class imbalance makes accuracy alone an inadequate evaluation metric.

---

## ⚙️ 4. Preprocessing and feature engineering

The modelling dataset was built from the following initial columns:

- `step`
- `type`
- `amount`
- `isFraud` (target)

Raw transaction identifiers were excluded because they are high-cardinality identifiers. The existing `isFlaggedFraud` field was also excluded from the model input.

### Derived feature

A feature named `hour` was created from `step`:

```python
df_model["hour"] = df_model["step"] % 24
```

This is a repeating 24-step-cycle feature. **It should not be interpreted as a verified real-world clock hour.**

### Categorical encoding

The transaction type was one-hot encoded:

```python
df_model = pd.get_dummies(
    df_model,
    columns=["type"],
    dtype=int
)
```

### Final model inputs

| Feature | Meaning |
|---|---|
| `step` | Transaction time-step index |
| `amount` | Transaction amount |
| `hour` | Derived 24-step-cycle feature |
| `type_CASH_IN` | CASH_IN indicator |
| `type_CASH_OUT` | CASH_OUT indicator |
| `type_DEBIT` | DEBIT indicator |
| `type_PAYMENT` | PAYMENT indicator |
| `type_TRANSFER` | TRANSFER indicator |

**Target:** `isFraud` — `0` for legitimate and `1` for fraudulent.

---

## 🤖 5. Models evaluated

| Model | Role in the experiments |
|---|---|
| Logistic Regression | Baseline classifier |
| Balanced Logistic Regression | Tests class weighting |
| Random Forest | Tree-based ensemble |
| XGBoost | Gradient-boosted tree model |

Class weighting was investigated to address the minority fraud class. The balanced Logistic Regression and Random Forest experiments used `class_weight="balanced"`.

---

## 📈 6. Model evaluation

Because the target is highly imbalanced, the metrics below refer to the **fraud class (class 1)**.

### Experiment A — Stratified random 80:20 split

| Model | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Logistic Regression | 8% | 0.24% | 0.48% |
| Balanced Logistic Regression | 0.61% | 85.5% | 1.2% |
| Random Forest | 74% | 45.3% | **56%** |
| XGBoost | **86%** | 35.1% | 50% |

**Observation:** Random Forest achieved the highest fraud-class F1-score in the random-split experiments. XGBoost had higher precision. Balanced Logistic Regression achieved high recall but generated a very large number of false positives.

### Experiment B — Chronological validation

To test on later transactions, the data was split by `step`:

| Partition | Step range | Transactions |
|---|---:|---:|
| Training | 1–594 | 6,239,040 |
| Testing | 595–743 | 123,580 |

The chronological test set contained **1,654 fraudulent transactions**.

| Model | Fraud precision | Fraud recall | Fraud F1-score |
|---|---:|---:|---:|
| Random Forest | 85.15% | 20.80% | 33.45% |
| **XGBoost** | **75.00%** | **27.39%** | **40.15%** |

### Chronological confusion matrix — XGBoost

| | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| **Actual legitimate** | 121,775 | 151 |
| **Actual fraud** | 1,201 | 453 |

```mermaid
flowchart LR
    A["Chronological test set<br/>123,580 transactions"] --> B["XGBoost predictions"]
    B --> C["453 fraud cases detected"]
    B --> D["1,201 fraud cases missed"]
    B --> E["151 legitimate cases flagged"]
    B --> F["121,775 legitimate cases correctly classified"]
```

### Model selection and interpretation

XGBoost was selected as the **leading candidate for the demonstration application** because it achieved higher fraud recall and F1-score than Random Forest in chronological validation.

However, its chronological recall was only **27.39%**: it detected 453 out of 1,654 fraud cases and missed 1,201. This is a material limitation, not a result to hide. The model is not suitable for real financial decision-making.

---

## 🖥️ 7. Interactive Streamlit application

The trained model is integrated into a Streamlit application.

### Application capabilities

- Enter a transaction amount.
- Enter a transaction step.
- Select a transaction type.
- Receive a model classification.
- View an estimated fraud probability.
- Explore dataset-level transaction analytics.
- Review model evaluation results and project limitations.

### Prediction flow

```mermaid
flowchart TD
    A["User enters transaction details"] --> B["Build model input features"]
    B --> C["Load saved XGBoost model"]
    C --> D["Generate prediction"]
    D --> E{"Predicted class"}
    E -->|"0"| F["Legitimate"]
    E -->|"1"| G["Potential fraud"]
```

<div align="center">

### 🚀 Launch the live application

[![Open Streamlit App](https://img.shields.io/badge/OPEN_LIVE_APPLICATION-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://financial-transaction-fraud-detection-ml.streamlit.app/)

</div>

### Application screenshot

Add a screenshot of the deployed application to `images/streamlit-preview.png`, then the preview below will render:

```markdown
![Streamlit application preview](images/streamlit-preview.png)
```

---

## 🧰 8. Technology stack

| Technology | Usage |
|---|---|
| Python | Core programming language |
| Pandas and NumPy | Data manipulation and numerical operations |
| Matplotlib and Seaborn | Exploratory data visualisation |
| Scikit-learn | Preprocessing, model training, and evaluation |
| XGBoost | Selected classification model |
| Hugging Face Datasets | Dataset loading |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Plotly | Interactive application charts |
| Jupyter Notebook | Experimentation and analysis |
| GitHub | Source-code hosting and version control |

---

## 📁 9. Repository structure

```text
Financial-Transaction-Fraud-Detection/
│
├── Fraud_Detection.ipynb       # EDA, preprocessing, modelling and evaluation
├── app.py                      # Streamlit application
├── fraud_detection_model.pkl   # Saved XGBoost model
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── images/
    └── streamlit-preview.png   # Optional application screenshot
```

---

## 🚀 10. Run locally

### Requirements

- Python 3.x
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/omshete12/Financial-Transaction-Fraud-Detection.git
```

### 2. Open the project directory

```bash
cd Financial-Transaction-Fraud-Detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

### 5. Open in your browser

```text
http://localhost:8501
```

---

## ⚠️ 11. Limitations and responsible use

1. **Synthetic data:** PaySim is synthetic. Results do not establish performance on real-world banking transactions.
2. **Severe class imbalance:** Fraud accounts for approximately 0.129% of the dataset.
3. **Missed fraud cases:** Chronological XGBoost recall is 27.39%; most fraud cases in that test partition were not detected.
4. **Limited features:** The model uses a small set of transaction attributes and does not incorporate richer customer histories or behavioural sequences.
5. **Generalisation:** Independent validation on representative real-world data would be required before any operational use.
6. **Demonstration only:** The Streamlit application is an educational portfolio project. It must not be used to approve, reject, block, or investigate actual financial transactions.

---

## 🔭 12. Potential next steps

- Engineer features from transaction histories and customer behaviour.
- Evaluate probability calibration and decision thresholds.
- Test on additional datasets and more realistic validation scenarios.
- Investigate model monitoring and data drift.
- Build a more robust, reproducible preprocessing and inference pipeline.

These are possible future improvements, not features claimed to be implemented in the current version.

---

## 👨‍💻 13. Author

<div align="center">

### Om Shete

MSc Artificial Intelligence & Data Science

Interested in Machine Learning, Data Science, and Data Engineering.

[![GitHub](https://img.shields.io/badge/GitHub-omshete12-181717?style=for-the-badge&logo=github)](https://github.com/omshete12)

**Repository:** [Financial-Transaction-Fraud-Detection](https://github.com/omshete12/Financial-Transaction-Fraud-Detection)

**Live application:** [financial-transaction-fraud-detection-ml.streamlit.app](https://financial-transaction-fraud-detection-ml.streamlit.app/)

</div>

---

## 🙏 14. References and acknowledgements

- [AMLGraphX-PaySim dataset — Hugging Face](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim)
- [Scikit-learn documentation](https://scikit-learn.org/)
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [Streamlit documentation](https://docs.streamlit.io/)

---

<div align="center">

**Built with Python · Machine Learning · XGBoost · Streamlit**

If you find this project useful, consider giving the repository a ⭐

</div>
