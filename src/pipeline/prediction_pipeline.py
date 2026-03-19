import sys
import pandas as pd
from dataclasses import dataclass

from src.utils.logger import logging
from src.utils.exception import CustomException
from src.utils.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features: pd.DataFrame):
        """
        Loads preprocessor & model, transforms input,
        and returns loan status prediction.

        Args:
            features (pd.DataFrame): raw input features

        Returns:
            prediction (np.ndarray): 0 = Not Default, 1 = Default
        """
        try:
            # ── Load preprocessor and model ──
            preprocessor = load_object("artifacts/preprocessor.pkl")
            model        = load_object("artifacts/model.pkl")

            logging.info("Preprocessor and model loaded successfully")

            # ── Transform input features ──
            features_scaled = preprocessor.transform(features)
            logging.info(f"Input transformed — shape: {features_scaled.shape}")

            # ── Predict ──
            prediction = model.predict(features_scaled)
            logging.info(f"Prediction made: {prediction}")

            return prediction

        except Exception as e:
            raise CustomException(e, sys)


@dataclass
class CustomData:
    """
    Maps form/API input to a DataFrame
    matching the training data columns.
    """
    person_age:                      int
    person_gender:                   str
    person_education:                str
    person_income:                   float
    person_emp_exp:                  int
    person_home_ownership:           str
    loan_amnt:                       float
    loan_intent:                     str
    loan_int_rate:                   float
    loan_percent_income:             float
    cb_person_cred_hist_length:      float
    credit_score:                    int
    previous_loan_defaults_on_file:  str

    def get_data_as_dataframe(self) -> pd.DataFrame:
        """
        Converts input data into a single-row DataFrame
        for prediction.
        """
        try:
            data = {
                "person_age":                     [self.person_age],
                "person_gender":                  [self.person_gender],
                "person_education":               [self.person_education],
                "person_income":                  [self.person_income],
                "person_emp_exp":                 [self.person_emp_exp],
                "person_home_ownership":          [self.person_home_ownership],
                "loan_amnt":                      [self.loan_amnt],
                "loan_intent":                    [self.loan_intent],
                "loan_int_rate":                  [self.loan_int_rate],
                "loan_percent_income":            [self.loan_percent_income],
                "cb_person_cred_hist_length":     [self.cb_person_cred_hist_length],
                "credit_score":                   [self.credit_score],
                "previous_loan_defaults_on_file": [self.previous_loan_defaults_on_file],
            }

            df = pd.DataFrame(data)
            logging.info(f"Input DataFrame created:\n{df}")
            return df

        except Exception as e:
            raise CustomException(e, sys)