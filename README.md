# 💬 WhatsApp Chat Analyzer — TriNet Associate Data Scientist Portfolio Project

A comprehensive WhatsApp chat analysis project demonstrating end-to-end data science capabilities directly aligned with the **TriNet Associate Data Scientist** job description: data cleaning, EDA, feature engineering, hypothesis testing, machine learning (regression, classification, clustering, forecasting), NLP, GenAI prompt engineering experimentation, and an interactive Streamlit dashboard.

---

## 🗂️ Project Structure

```
whatsapp_chat_nalysis/
├── chat.txt                  # Raw WhatsApp chat export
├── chat.md                   # Formatted chat markdown archive
├── preprocessing_data.py     # Primary preprocessing & feature engineering engine
├── helper.py                 # Core analytical module (EDA, Stats, ML, NLP, GenAI)
├── app.py                    # Multi-tab interactive Streamlit dashboard
├── test_all.py               # Complete automated end-to-end validation test suite
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation & execution guide
```

---

## 🚀 Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Preprocessing Standalone
```bash
python preprocessing_data.py
```

### 3. Run Automated End-to-End Test Suite
```bash
python test_all.py
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

---

## 📊 Project Phases & Technical Architecture

### Phase 1 — Data Cleaning, Transformation & Quality Assessment
- **Engine:** [preprocessing_data.py](file:///D:/whatsapp_chat_nalysis/preprocessing_data.py)
- Regex-based parsing of WhatsApp export format with full multi-line message handling.
- Removal of duplicate messages, whitespace normalization, and filtering media flags (`<image omitted>`, etc.).
- Robust temporal feature extraction (`year`, `month`, `month_num`, `day`, `day_name`, `hour`, `minute`, `second`, `period`).
- Data hygiene reporting: null values, duplicates, completeness metrics.

### Phase 2 — Exploratory Data Analysis (EDA)
- **Engine:** [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py)
- **Temporal Analysis:** Monthly & daily message volume trajectories.
- **Activity Maps:** Day-of-week distributions and 24-hour heatmaps (`Day × Hour`).
- **Participant Analysis:** Message counts, relative contribution percentage, and word counts per user.
- **Lexical Profiling:** Stopword-filtered word clouds (Hinglish + English) and top n-grams.
- **Emoji Analytics:** Emoji frequency ranking and visual bar charts.
- **Anomaly Detection:** Statistical spike identification using z-score thresholding ($|z| > 2$).

### Phase 3 — Feature Engineering & Statistical Hypothesis Testing
- **Engineered Features:** `msg_length`, `word_count`, `has_emoji`, `has_media`, `has_link`, `is_weekend`, `response_time_min`.
- **Statistical Tests:**
  - **H1 (Welch's t-test):** Testing significant differences between weekday and weekend communication volume.
  - **H2 (One-Way ANOVA):** Testing whether mean message length varies across participants.
  - **H3 (Spearman Rank Correlation):** Testing monotonic correlation between conversational response delay and hour of the day.

### Phase 4 — Statistical & Machine Learning Models
| Model Type | Problem Statement | Algorithms | Evaluation Metrics |
|------------|-------------------|------------|--------------------|
| **Regression** | Predict daily message volume | Linear Regression, Random Forest Regressor | Test RMSE, Test MAE, Test $R^2$, 5-Fold CV $R^2$ |
| **Classification** | Predict message sender | Logistic Regression, Random Forest Classifier, Gaussian Naive Bayes | Accuracy, Weighted Precision, Recall, F1, 5-Fold CV Accuracy, Confusion Matrix |
| **Clustering** | Unsupervised behavioural segmentation | K-Means + PCA (2D Projection) | Elbow Method (Inertia), Silhouette Score ($s = 0.72$), Centroid Profiles |
| **Forecasting** | Forecast future daily message trends | ARIMA(2,1,2) | Test RMSE, Test MAE, MAPE, AIC |

### Phase 5 — NLP, Sentiment Analysis & Topic Modelling
- **Sentiment Analysis:** TextBlob polarity scoring per message with class categorization (Positive / Neutral / Negative).
- **Sentiment Trajectory:** Longitudinal daily sentiment tracking over time.
- **Topic Modelling:** Latent Dirichlet Allocation (LDA) for unsupervised topic extraction with custom Hinglish + English stopwords.

### Phase 5.3 — GenAI & Prompt Engineering Experimentation
- *Directly targets the JD requirement: "Support experimentation activities such as prompt execution, output validation, and model testing".*
- 4 production-grade prompt templates: Executive Summary, Action Item & Owner Extraction, Tone & Risk Assessment, Topic & Sentiment Categorization.
- Automated output validation against strict schemas, hallucination boundaries, and structured quality rubrics.

### Phase 6 — Model Validation & Reproducibility
- Stratified 80/20 train/test splits.
- 5-Fold cross-validation across all supervised models.
- Overfitting checks (train vs test metric comparison).
- Deterministic random states (`random_state=42`) for full reproducibility.

### Phase 7 — Interactive User Interface (Streamlit)
- **App:** [app.py](file:///D:/whatsapp_chat_nalysis/app.py)
- 8 dedicated tabs covering all project phases from data quality to GenAI experiments.
- Real-time participant filtering, interactive plots, and prompt testing.

---

## 🎯 Direct Alignment with TriNet Associate Data Scientist JD

| TriNet JD Requirement | Implemented Feature in Project | File & Location |
|-----------------------|--------------------------------|-----------------|
| **Data cleaning, transformation, and preparation** | Clean regex parsing, whitespace stripping, missing value handling | [preprocessing_data.py](file:///D:/whatsapp_chat_nalysis/preprocessing_data.py) |
| **Assess data quality issues & data readiness** | Automated data quality report with missingness, duplicates, distributions | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L93) |
| **Exploratory data analysis to identify patterns & anomalies** | Activity heatmaps, monthly/daily trends, z-score anomaly detection | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L125) |
| **Hypothesis testing & structured analysis** | Welch's t-test, One-Way ANOVA, Spearman correlation | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L265) |
| **Regression, classification, clustering, forecasting** | Linear Regression, RF, Logistic Regression, Naive Bayes, K-Means, ARIMA | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L358) |
| **Model validation using standard metrics** | RMSE, MAE, $R^2$, Accuracy, Precision, Recall, F1, Silhouette, 5-Fold CV | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L380) |
| **Exposure to NLP & LLM-based techniques** | Sentiment analysis, LDA topic modelling, prompt engineering experiments | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L600) |
| **Prompt execution, output validation, model testing** | GenAI laboratory with 4 prompt templates, schema checks, validation rubric | [helper.py](file:///D:/whatsapp_chat_nalysis/helper.py#L690), [app.py](file:///D:/whatsapp_chat_nalysis/app.py#L400) |
| **Reproducibility & Coding standards** | Modular structure, docstrings, typing, test suite | [test_all.py](file:///D:/whatsapp_chat_nalysis/test_all.py) |

---

## 🧪 Test Verification

To run all validation checks:
```bash
python test_all.py
```
Output:
```
============================================================
TEST 1: Testing preprocessing_data.py standalone and import: ✅ 710 rows, 18 columns.
TEST 2: Testing Phase 1 - Data Quality Report: ✅ Validated.
TEST 3: Testing Phase 2 - EDA & Visualizations: ✅ Validated.
TEST 4: Testing Phase 3 - Hypothesis Testing: ✅ H1, H2, H3 Validated.
TEST 5: Testing Phase 4 - Machine Learning Models: ✅ Regression, Classification, Clustering, ARIMA Validated.
TEST 6: Testing Phase 5 - NLP & Sentiment Analysis: ✅ Sentiment & LDA Validated.
TEST 7: Testing Phase 5.3 - GenAI & Prompt Engineering: ✅ Validated.
🎉 ALL TESTS PASSED SUCCESSFULLY!
============================================================
```
