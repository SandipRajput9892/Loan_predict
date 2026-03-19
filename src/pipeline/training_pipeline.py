import sys

from src.utils.logger import logging
from src.utils.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        """
        Runs the complete training pipeline:
        DataIngestion → DataTransformation → ModelTrainer
        """
        try:
            logging.info("=" * 60)
            logging.info("Training Pipeline Started")
            logging.info("=" * 60)

            # ── Step 1: Data Ingestion ──
            logging.info("Step 1: Data Ingestion")
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()
            logging.info(f"Train path: {train_path}")
            logging.info(f"Test  path: {test_path}")

            # ── Step 2: Data Transformation ──
            logging.info("Step 2: Data Transformation")
            transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = \
                transformation.initiate_data_transformation(
                    train_path, test_path
                )
            logging.info(f"Preprocessor saved at: {preprocessor_path}")

            # ── Step 3: Model Training ──
            logging.info("Step 3: Model Training")
            trainer = ModelTrainer()
            accuracy = trainer.initiate_model_trainer(train_arr, test_arr)

            logging.info("=" * 60)
            logging.info(
                f"Training Pipeline Completed | Best Accuracy: {accuracy:.4f}"
            )
            logging.info("=" * 60)

            return accuracy

        except Exception as e:
            raise CustomException(e, sys)


# ─────────────────────────────────────────────
# Run: python -m src.pipeline.train_pipeline
# ─────────────────────────────────────────────
if __name__ == "__main__":
    pipeline = TrainPipeline()
    accuracy = pipeline.run_pipeline()
    print(f"\nTraining Complete! Best Model Accuracy: {accuracy:.4f}")