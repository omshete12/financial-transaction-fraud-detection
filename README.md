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


Workflow summary
Stage	Work performed
Data loading	Loaded the dataset from Hugging Face
EDA	Inspected class distribution, transaction types, amounts, and balance patterns
Preprocessing	Selected modelling columns and encoded transaction type
Feature engineering	Derived a repeating 24-step cycle feature from step
Modelling	Compared Logistic Regression, balanced Logistic Regression, Random Forest, and XGBoost
Evaluation	Examined precision, recall, F1-score, and confusion matrices
Validation	Tested on later transaction steps
Application	Integrated the saved XGBoost model into Streamlit


📊 3. Dataset
Dataset: AMLGraphX-PaySim on Hugging Face

The dataset contains synthetic mobile-money transactions. It is useful for experimentation and learning, but it is not a substitute for real banking transaction data.
Dataset profile
Metric	Value
Total transactions	6,362,620
Original columns	11
Legitimate transactions	6,354,407
Fraudulent transactions	8,213
Legitimate share	99.871%
Fraud share	0.129%


Class distribution
#chatgpt-mermaid-_r_6kh_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_6kh_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_6kh_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_6kh_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-_r_6kh_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6kh_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_6kh_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_6kh_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_6kh_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_6kh_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_6kh_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_6kh_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6kh_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6kh_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-_r_6kh_ p{margin:0;}#chatgpt-mermaid-_r_6kh_ .pieCircle{stroke:rgb(0, 0, 0);stroke-width:2px;opacity:0.7;}#chatgpt-mermaid-_r_6kh_ .pieCircle.highlighted{scale:1.05;opacity:1;}#chatgpt-mermaid-_r_6kh_ .pieCircle.highlightedOnHover:hover{transition-duration:250ms;scale:1.05;opacity:1;}#chatgpt-mermaid-_r_6kh_ .pieOuterCircle{stroke:rgb(0, 0, 0);stroke-width:2px;fill:none;}#chatgpt-mermaid-_r_6kh_ .pieTitleText{text-anchor:middle;font-size:25px;fill:rgb(237, 237, 237);font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}#chatgpt-mermaid-_r_6kh_ .slice{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";fill:rgb(237, 237, 237);font-size:17px;}#chatgpt-mermaid-_r_6kh_ .legend text{fill:rgb(237, 237, 237);font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:17px;}#chatgpt-mermaid-_r_6kh_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_6kh_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_6kh_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_6kh_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_6kh_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_6kh_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6kh_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_6kh_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6kh_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}100%Transaction class distributionLegitimate — 99.871% [6354407]Fraud — 0.129% [8213]




Transaction categories
- CASH_IN
- CASH_OUT
- DEBIT
- PAYMENT
- TRANSFER
EDA observations
- Fraud represents approximately 0.13% of all records.
- Fraud cases in this dataset occur in CASH_OUT and TRANSFER transactions.
- Fraudulent transactions have a higher average transaction amount than legitimate transactions.
- The class imbalance makes accuracy alone an inadequate evaluation metric.
⚙️ 4. Preprocessing and feature engineering
The modelling dataset was built from the following initial columns:
- step
- type
- amount
- isFraud (target)
Raw transaction identifiers were excluded because they are high-cardinality identifiers. The existing isFlaggedFraud field was also excluded from the model input.
Derived feature
A feature named hour was created from step:
df_model["hour"] = df_model["step"] % 24


This is a repeating 24-step-cycle feature. It should not be interpreted as a verified real-world clock hour.
Categorical encoding
The transaction type was one-hot encoded:
df_model = pd.get_dummies(    df_model,    columns=["type"],    dtype=int)


Final model inputs
Feature	Meaning
step	Transaction time-step index
amount	Transaction amount
hour	Derived 24-step-cycle feature
type_CASH_IN	CASH_IN indicator
type_CASH_OUT	CASH_OUT indicator
type_DEBIT	DEBIT indicator
type_PAYMENT	PAYMENT indicator
type_TRANSFER	TRANSFER indicator


Target: isFraud — 0 for legitimate and 1 for fraudulent.
🤖 5. Models evaluated
Model	Role in the experiments
Logistic Regression	Baseline classifier
Balanced Logistic Regression	Tests class weighting
Random Forest	Tree-based ensemble
XGBoost	Gradient-boosted tree model


Class weighting was investigated to address the minority fraud class. The balanced Logistic Regression and Random Forest experiments used class_weight="balanced".
📈 6. Model evaluation
Because the target is highly imbalanced, the metrics below refer to the fraud class (class 1).
Experiment A — Stratified random 80:20 split
Model	Precision	Recall	F1-score
Logistic Regression	8%	0.24%	0.48%
Balanced Logistic Regression	0.61%	85.5%	1.2%
Random Forest	74%	45.3%	56%
XGBoost	86%	35.1%	50%


Observation: Random Forest achieved the highest fraud-class F1-score in the random-split experiments. XGBoost had higher precision. Balanced Logistic Regression achieved high recall but generated a very large number of false positives.
Experiment B — Chronological validation
To test on later transactions, the data was split by step:
Partition	Step range	Transactions
Training	1–594	6,239,040
Testing	595–743	123,580


The chronological test set contained 1,654 fraudulent transactions.
Model	Fraud precision	Fraud recall	Fraud F1-score
Random Forest	85.15%	20.80%	33.45%
XGBoost	75.00%	27.39%	40.15%


Chronological confusion matrix — XGBoost
	Predicted legitimate	Predicted fraud
Actual legitimate	121,775	151
Actual fraud	1,201	453


#chatgpt-mermaid-_r_6l4_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_6l4_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_6l4_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_6l4_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-_r_6l4_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_6l4_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_6l4_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_6l4_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_6l4_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_6l4_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6l4_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6l4_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-_r_6l4_ p{margin:0;}#chatgpt-mermaid-_r_6l4_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_6l4_ .label text,#chatgpt-mermaid-_r_6l4_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ .node rect,#chatgpt-mermaid-_r_6l4_ .node circle,#chatgpt-mermaid-_r_6l4_ .node ellipse,#chatgpt-mermaid-_r_6l4_ .node polygon,#chatgpt-mermaid-_r_6l4_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .rough-node .label text,#chatgpt-mermaid-_r_6l4_ .node .label text,#chatgpt-mermaid-_r_6l4_ .image-shape .label,#chatgpt-mermaid-_r_6l4_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_6l4_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .rough-node .label,#chatgpt-mermaid-_r_6l4_ .node .label,#chatgpt-mermaid-_r_6l4_ .image-shape .label,#chatgpt-mermaid-_r_6l4_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_6l4_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_6l4_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6l4_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6l4_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-_r_6l4_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_6l4_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-_r_6l4_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_6l4_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-_r_6l4_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_6l4_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6l4_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_6l4_ .icon-shape,#chatgpt-mermaid-_r_6l4_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_6l4_ .icon-shape p,#chatgpt-mermaid-_r_6l4_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-_r_6l4_ .icon-shape .label rect,#chatgpt-mermaid-_r_6l4_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_6l4_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_6l4_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_6l4_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_6l4_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_6l4_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_6l4_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_6l4_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_6l4_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6l4_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_6l4_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6l4_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_6l4_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_6l4_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_6l4_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_6l4_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .node rect,#chatgpt-mermaid-_r_6l4_ .node circle,#chatgpt-mermaid-_r_6l4_ .node ellipse,#chatgpt-mermaid-_r_6l4_ .node polygon,#chatgpt-mermaid-_r_6l4_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_6l4_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_6l4_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_6l4_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_6l4_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6l4_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Chronological test set123,580 transactionsXGBoost predictions453 fraud cases detected1,201 fraud cases missed151 legitimate cases flagged121,775 legitimate casescorrectly classified




Model selection and interpretation
XGBoost was selected as the leading candidate for the demonstration application because it achieved higher fraud recall and F1-score than Random Forest in chronological validation.

However, its chronological recall was only 27.39%: it detected 453 out of 1,654 fraud cases and missed 1,201. This is a material limitation, not a result to hide. The model is not suitable for real financial decision-making.
🖥️ 7. Interactive Streamlit application
The trained model is integrated into a Streamlit application.
Application capabilities
- Enter a transaction amount.
- Enter a transaction step.
- Select a transaction type.
- Receive a model classification.
- View an estimated fraud probability.
- Explore dataset-level transaction analytics.
- Review model evaluation results and project limitations.
Prediction flow
#chatgpt-mermaid-_r_6lb_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_6lb_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_6lb_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_6lb_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-_r_6lb_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_6lb_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_6lb_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_6lb_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_6lb_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_6lb_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6lb_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6lb_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-_r_6lb_ p{margin:0;}#chatgpt-mermaid-_r_6lb_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_6lb_ .label text,#chatgpt-mermaid-_r_6lb_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ .node rect,#chatgpt-mermaid-_r_6lb_ .node circle,#chatgpt-mermaid-_r_6lb_ .node ellipse,#chatgpt-mermaid-_r_6lb_ .node polygon,#chatgpt-mermaid-_r_6lb_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .rough-node .label text,#chatgpt-mermaid-_r_6lb_ .node .label text,#chatgpt-mermaid-_r_6lb_ .image-shape .label,#chatgpt-mermaid-_r_6lb_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_6lb_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .rough-node .label,#chatgpt-mermaid-_r_6lb_ .node .label,#chatgpt-mermaid-_r_6lb_ .image-shape .label,#chatgpt-mermaid-_r_6lb_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_6lb_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_6lb_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6lb_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6lb_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-_r_6lb_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_6lb_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-_r_6lb_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_6lb_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-_r_6lb_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_6lb_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_6lb_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_6lb_ .icon-shape,#chatgpt-mermaid-_r_6lb_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_6lb_ .icon-shape p,#chatgpt-mermaid-_r_6lb_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-_r_6lb_ .icon-shape .label rect,#chatgpt-mermaid-_r_6lb_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_6lb_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_6lb_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_6lb_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_6lb_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_6lb_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_6lb_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_6lb_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_6lb_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6lb_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_6lb_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_6lb_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_6lb_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_6lb_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_6lb_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_6lb_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .node rect,#chatgpt-mermaid-_r_6lb_ .node circle,#chatgpt-mermaid-_r_6lb_ .node ellipse,#chatgpt-mermaid-_r_6lb_ .node polygon,#chatgpt-mermaid-_r_6lb_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_6lb_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_6lb_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_6lb_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_6lb_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_6lb_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}User enters transaction detailsBuild model input featuresLoad saved XGBoost modelGenerate predictionPredicted classLegitimatePotential fraud01




<div align="center">🚀 Launch the live application

</div>Application screenshot
Add a screenshot of the deployed application to images/streamlit-preview.png, then the preview below will render:
![Streamlit application preview](images/streamlit-preview.png)

🧰 8. Technology stack
Technology	Usage
Python	Core programming language
Pandas and NumPy	Data manipulation and numerical operations
Matplotlib and Seaborn	Exploratory data visualisation
Scikit-learn	Preprocessing, model training, and evaluation
XGBoost	Selected classification model
Hugging Face Datasets	Dataset loading
Joblib	Saving and loading the trained model
Streamlit	Interactive web application
Plotly	Interactive application charts
Jupyter Notebook	Experimentation and analysis
GitHub	Source-code hosting and version control


📁 9. Repository structure
Financial-Transaction-Fraud-Detection/
│
├── Fraud_Detection.ipynb       # EDA, preprocessing, modelling and evaluation
├── app.py                      # Streamlit application
├── fraud_detection_model.pkl   # Saved XGBoost model
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── images/
    └── streamlit-preview.png   # Optional application screenshot

🚀 10. Run locally
Requirements
- Python 3.x
- pip
- Git
1. Clone the repository
git clone https://github.com/omshete12/Financial-Transaction-Fraud-Detection.git

2. Open the project directory
cd Financial-Transaction-Fraud-Detection

3. Install dependencies
pip install -r requirements.txt

4. Run the application
streamlit run app.py

5. Open in your browser
http://localhost:8501

⚠️ 11. Limitations and responsible use
1. Synthetic data: PaySim is synthetic. Results do not establish performance on real-world banking transactions.
2. Severe class imbalance: Fraud accounts for approximately 0.129% of the dataset.
3. Missed fraud cases: Chronological XGBoost recall is 27.39%; most fraud cases in that test partition were not detected.
4. Limited features: The model uses a small set of transaction attributes and does not incorporate richer customer histories or behavioural sequences.
5. Generalisation: Independent validation on representative real-world data would be required before any operational use.
6. Demonstration only: The Streamlit application is an educational portfolio project. It must not be used to approve, reject, block, or investigate actual financial transactions.
🔭 12. Potential next steps
- Engineer features from transaction histories and customer behaviour.
- Evaluate probability calibration and decision thresholds.
- Test on additional datasets and more realistic validation scenarios.
- Investigate model monitoring and data drift.
- Build a more robust, reproducible preprocessing and inference pipeline.
These are possible future improvements, not features claimed to be implemented in the current version.
👨‍💻 13. Author
<div align="center">Om Shete
MSc Artificial Intelligence & Data Science

Interested in Machine Learning, Data Science, and Data Engineering.

Repository: Financial-Transaction-Fraud-Detection

Live application: financial-transaction-fraud-detection-ml.streamlit.app
</div>🙏 14. References and acknowledgements
- AMLGraphX-PaySim dataset — Hugging Face
- Scikit-learn documentation
- XGBoost documentation
- Streamlit documentation
<div align="center">Built with Python · Machine Learning · XGBoost · Streamlit

If you find this project useful, consider giving the repository a ⭐
</div>
```
