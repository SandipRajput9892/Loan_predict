# 🏦 Loan Default Prediction System

## 📌 Overview
A Machine Learning web application that predicts whether a 
loan applicant will **repay** or **default** on their loan, 
based on their personal, financial and credit history data.

## 🎯 Problem Statement
Banks and financial institutions face huge losses due to loan 
defaults. This system helps predict high-risk applicants 
**before** approving the loan — saving time, money and risk.

## 💡 How It Works
- Trained on 45,000+ past customer records
- New customer fills the form
- Model compares with past patterns
- Instant prediction in milliseconds

## 🛠️ Tech Stack
- **Language**   : Python 3.10
- **ML Models**  : XGBoost, Random Forest, Gradient Boosting
- **Backend**    : FastAPI + Uvicorn
- **Frontend**   : HTML, CSS, Jinja2
- **Libraries**  : Scikit-learn, Pandas, NumPy
- **Logging**    : Python logging module
- **Deployment** : Docker ready

## 📊 Input Features
| Feature | Description |
|---|---|
| Age, Gender, Education | Personal info |
| Income, Employment Exp | Financial info |
| Loan Amount, Intent, Rate | Loan details |
| Credit Score, History | Credit info |
| Previous Defaults | Risk indicator |

## 🏗️ Project Structure
src/
├── components/
│   ├── data_ingestion.py
│   ├── data_transformation.py
│   └── model_trainer.py
├── pipeline/
│   ├── training_pipeline.py
│   └── prediction_pipeline.py
└── utils/
    ├── logger.py
    ├── exception.py
    └── utils.py

## ⚡ Quick Start
# Install dependencies
pip install -r requirements.txt

# Train the model
python main.py

# Run the app
uvicorn app:app --reload

# Open browser
http://localhost:8000

## 📈 Models Compared
| Model | Accuracy |
|---|---|
| XGBoost | Best ✅ |
| Random Forest | High |
| Gradient Boosting | High |
| Logistic Regression | Baseline |

## 👨‍💻 Author
Sandip Bilwal
AI/ML Engineer
```

---

## For GitHub Topics/Tags
```
machine-learning  loan-prediction  python  
fastapi  xgboost  scikit-learn  classification  
random-forest  data-science  ml-project
```

---

## One Line Bio for LinkedIn
```
🏦 Built a Loan Default Prediction System using XGBoost & FastAPI 
that predicts loan risk based on 45,000+ customer records with 
real-time predictions via REST API