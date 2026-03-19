import os
import sys
import pickle
import numpy as np
import pandas as pd
import yaml

from src.utils.logger import logging
from src.utils.exception import CustomException


def save_object(file_path: str, obj):
    """
    Saves any Python object (model, preprocessor, etc.)
    as a .pkl file to the given file path.
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

        logging.info(f"Object saved successfully at: {file_path}")

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: str):
    """
    Loads and returns a Python object from a .pkl file.
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found at: {file_path}")

        with open(file_path, "rb") as file_obj:
            obj = pickle.load(file_obj)

        logging.info(f"Object loaded successfully from: {file_path}")
        return obj

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models: dict) -> dict:
    """
    Trains and evaluates multiple models.
    Returns a dict of model_name -> test accuracy score.
    """
    try:
        from sklearn.metrics import accuracy_score

        report = {}

        for model_name, model in models.items():
            logging.info(f"Training model: {model_name}")

            # Train
            model.fit(X_train, y_train)

            # Predict
            y_train_pred = model.predict(X_train)
            y_test_pred  = model.predict(X_test)

            # Score
            train_score = accuracy_score(y_train, y_train_pred)
            test_score  = accuracy_score(y_test,  y_test_pred)

            logging.info(
                f"{model_name} — Train Accuracy: {train_score:.4f} | "
                f"Test Accuracy: {test_score:.4f}"
            )

            report[model_name] = test_score

        return report

    except Exception as e:
        raise CustomException(e, sys)


def get_best_model(report: dict):
    """
    Returns the name and score of the best performing model
    from the evaluation report.
    """
    try:
        best_model_name  = max(report, key=report.get)
        best_model_score = report[best_model_name]

        logging.info(
            f"Best model: {best_model_name} "
            f"with Test Accuracy: {best_model_score:.4f}"
        )

        return best_model_name, best_model_score

    except Exception as e:
        raise CustomException(e, sys)


def read_yaml(file_path: str) -> dict:
    """
    Reads a YAML config file (params.yaml) and
    returns its contents as a dictionary.
    """
    try:
        with open(file_path, "r") as f:
            content = yaml.safe_load(f)

        logging.info(f"YAML file loaded from: {file_path}")
        return content

    except Exception as e:
        raise CustomException(e, sys)


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """
    Loads a numpy array from a .npy file.
    """
    try:
        data = np.load(file_path)
        logging.info(f"Numpy array loaded from: {file_path}")
        return data

    except Exception as e:
        raise CustomException(e, sys)


def drop_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Drops specified columns from a DataFrame.
    """
    try:
        df = df.drop(columns=columns, axis=1)
        logging.info(f"Dropped columns: {columns}")
        return df

    except Exception as e:
        raise CustomException(e, sys)