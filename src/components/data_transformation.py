import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.utils.logger import logging
from src.utils.exception import CustomException
from src.utils.utils import save_object


# ─────────────────────────────────────────────
# Configuration — preprocessor save path
# ─────────────────────────────────────────────
@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join(
        "artifacts", "preprocessor.pkl"
    )


# ─────────────────────────────────────────────
# Data Transformation Class
# ─────────────────────────────────────────────
class DataTransformation:
    def __init__(self):
        self.transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        """
        Builds and returns a ColumnTransformer preprocessor:
        - Numerical columns  → Impute (median) + StandardScaler
        - Categorical columns → Impute (most_frequent) + OneHotEncoder
        """
        try:
            # ── Define columns ──
            numerical_columns = [
                "person_age",
                "person_income",
                "person_emp_exp",
                "loan_amnt",
                "loan_int_rate",
                "loan_percent_income",
                "cb_person_cred_hist_length",
                "credit_score",
            ]

            categorical_columns = [
                "person_gender",
                "person_education",
                "person_home_ownership",
                "loan_intent",
                "previous_loan_defaults_on_file",
            ]

            logging.info(f"Numerical columns  : {numerical_columns}")
            logging.info(f"Categorical columns: {categorical_columns}")

            # ── Numerical Pipeline ──
            numerical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
            ])

            # ── Categorical Pipeline ──
            categorical_pipeline = Pipeline(steps=[
                ("imputer",  SimpleImputer(strategy="most_frequent")),
                ("encoder",  OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )),
            ])

            # ── Combine into ColumnTransformer ──
            preprocessor = ColumnTransformer(transformers=[
                ("numerical",    numerical_pipeline,    numerical_columns),
                ("categorical",  categorical_pipeline,  categorical_columns),
            ])

            logging.info("Preprocessor pipeline created successfully")
            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path: str, test_path: str):
        """
        Reads train/test CSVs, applies preprocessing,
        saves preprocessor.pkl, and returns transformed arrays.

        Args:
            train_path (str): path to train.csv
            test_path  (str): path to test.csv

        Returns:
            train_arr  (np.ndarray)
            test_arr   (np.ndarray)
            preprocessor_path (str)
        """
        try:
            # ── Step 1: Load data ──
            train_df = pd.read_csv(train_path)
            test_df  = pd.read_csv(test_path)

            logging.info(
                f"Train shape: {train_df.shape} | Test shape: {test_df.shape}"
            )

            # ── Step 2: Define target column ──
            target_column = "loan_status"

            # ── Step 3: Split features and target ──
            X_train = train_df.drop(columns=[target_column], axis=1)
            y_train = train_df[target_column]

            X_test  = test_df.drop(columns=[target_column], axis=1)
            y_test  = test_df[target_column]

            logging.info("Separated features and target column")

            # ── Step 4: Get preprocessor ──
            preprocessor = self.get_data_transformer_object()

            # ── Step 5: Fit on train, transform both ──
            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed  = preprocessor.transform(X_test)

            logging.info("Preprocessing applied on train and test data")

            # ── Step 6: Combine features + target ──
            train_arr = np.c_[X_train_transformed, np.array(y_train)]
            test_arr  = np.c_[X_test_transformed,  np.array(y_test)]

            logging.info(
                f"Transformed Train shape: {train_arr.shape} | "
                f"Transformed Test shape : {test_arr.shape}"
            )

            # ── Step 7: Save preprocessor ──
            save_object(
                file_path=self.transformation_config.preprocessor_obj_file_path,
                obj=preprocessor
            )
            logging.info(
                f"Preprocessor saved at: "
                f"{self.transformation_config.preprocessor_obj_file_path}"
            )

            return (
                train_arr,
                test_arr,
                self.transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)


# ─────────────────────────────────────────────
# Run standalone test
# python -m src.components.data_transformation
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion

    # First run ingestion to get train/test paths
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    # Then run transformation
    transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = \
        transformation.initiate_data_transformation(train_path, test_path)

    print(f"Train array shape : {train_arr.shape}")
    print(f"Test  array shape : {test_arr.shape}")
    print(f"Preprocessor saved: {preprocessor_path}")