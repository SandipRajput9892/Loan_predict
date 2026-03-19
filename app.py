import sys
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from src.utils.logger import logging
from src.utils.exception import CustomException
from src.pipeline.prediction_pipeline import PredictPipeline, CustomData

# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────
app = FastAPI(
    title="Loan Default Predictor",
    description="Predicts whether a loan will be approved or defaulted",
    version="1.0.0"
)

# ── Templates & Static ──
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────
# Home Route
# ─────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": None}
    )


# ─────────────────────────────────────────────
# Prediction Route
# ─────────────────────────────────────────────
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    person_age:                      int   = Form(...),
    person_gender:                   str   = Form(...),
    person_education:                str   = Form(...),
    person_income:                   float = Form(...),
    person_emp_exp:                  int   = Form(...),
    person_home_ownership:           str   = Form(...),
    loan_amnt:                       float = Form(...),
    loan_intent:                     str   = Form(...),
    loan_int_rate:                   float = Form(...),
    loan_percent_income:             float = Form(...),
    cb_person_cred_hist_length:      float = Form(...),
    credit_score:                    int   = Form(...),
    previous_loan_defaults_on_file:  str   = Form(...),
):
    try:
        # ── Step 1: Map form data to CustomData ──
        data = CustomData(
            person_age                     = person_age,
            person_gender                  = person_gender,
            person_education               = person_education,
            person_income                  = person_income,
            person_emp_exp                 = person_emp_exp,
            person_home_ownership          = person_home_ownership,
            loan_amnt                      = loan_amnt,
            loan_intent                    = loan_intent,
            loan_int_rate                  = loan_int_rate,
            loan_percent_income            = loan_percent_income,
            cb_person_cred_hist_length     = cb_person_cred_hist_length,
            credit_score                   = credit_score,
            previous_loan_defaults_on_file = previous_loan_defaults_on_file,
        )

        logging.info("Form data received and mapped to CustomData")

        # ── Step 2: Convert to DataFrame ──
        features_df = data.get_data_as_dataframe()

        # ── Step 3: Predict ──
        pipeline   = PredictPipeline()
        prediction = pipeline.predict(features_df)

        # ── Step 4: Map result ──
        result           = "Loan Approved ✅" if prediction[0] == 1 else "Loan Defaulted ❌"
        prediction_class = "approved" if prediction[0] == 1 else "defaulted"

        logging.info(f"Prediction result: {result}")

        return templates.TemplateResponse(
            "index.html",
            {
                "request":          request,
                "result":           result,
                "prediction_class": prediction_class,
            }
        )

    except Exception as e:
        logging.error(f"Prediction failed: {str(e)}")
        raise CustomException(e, sys)


# ─────────────────────────────────────────────
# Health Check Route
# ─────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "message": "Loan Prediction App is running"}


# ─────────────────────────────────────────────
# Run with uvicorn
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)