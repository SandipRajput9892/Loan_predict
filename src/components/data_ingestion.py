import os
import sys
import pandas as pd
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.utils.logger import logging
from src.utils.exception import CustomException


# ─────────────────────────────────────────────
# Configuration — all paths defined here
# ─────────────────────────────────────────────
@dataclass
class DataIngestionConfig:
    raw_data_path: str   = os.path.join("artifacts", "raw.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str  = os.path.join("artifacts", "test.csv")


# ─────────────────────────────────────────────
# Data Ingestion Class
# ─────────────────────────────────────────────
class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        """
        Reads raw loan data, saves it, splits into
        train/test sets and saves them to artifacts folder.

        Returns:
            train_data_path (str)
            test_data_path  (str)
        """
        logging.info("Data Ingestion started")

        try:
            # ── Step 1: Read raw dataset ──
            df = pd.read_csv(
                os.path.join("notebook", "data", "loan_data.csv")
            )
            logging.info(
                f"Dataset loaded successfully — Shape: {df.shape}"
            )

            # ── Step 2: Create artifacts directory ──
            os.makedirs(
                os.path.dirname(self.ingestion_config.raw_data_path),
                exist_ok=True
            )

            # ── Step 3: Save raw data ──
            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False
            )
            logging.info(
                f"Raw data saved at: {self.ingestion_config.raw_data_path}"
            )

            # ── Step 4: Train / Test Split ──
            train_df, test_df = train_test_split(
                df,
                test_size=0.2,
                random_state=42
            )
            logging.info(
                f"Train size: {train_df.shape} | Test size: {test_df.shape}"
            )

            # ── Step 5: Save train & test splits ──
            train_df.to_csv(
                self.ingestion_config.train_data_path,
                index=False
            )
            test_df.to_csv(
                self.ingestion_config.test_data_path,
                index=False
            )
            logging.info(
                f"Train data saved at: {self.ingestion_config.train_data_path}"
            )
            logging.info(
                f"Test data saved at: {self.ingestion_config.test_data_path}"
            )

            logging.info("Data Ingestion completed successfully")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e, sys)


# ─────────────────────────────────────────────
# Run standalone test
# python -m src.components.data_ingestion
# ─────────────────────────────────────────────
if __name__ == "__main__":
    obj = DataIngestion()
    train_path, test_path = obj.initiate_data_ingestion()
    print(f"Train: {train_path}")
    print(f"Test : {test_path}")