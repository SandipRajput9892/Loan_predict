from src.utils.logger import logging
from src.utils.exception import CustomException
from src.pipeline.training_pipeline import TrainPipeline
import sys


def main():
    try:
        logging.info("=" * 60)
        logging.info("Loan Default Prediction — Main Pipeline Started")
        logging.info("=" * 60)

        # ── Run Training Pipeline ──
        pipeline = TrainPipeline()
        accuracy = pipeline.run_pipeline()

        logging.info("=" * 60)
        logging.info(f"Main Pipeline Completed | Best Accuracy: {accuracy:.4f}")
        logging.info("=" * 60)

        print("\n" + "=" * 60)
        print(f"  Training Complete!")
        print(f"  Best Model Accuracy : {accuracy:.4f}")
        print(f"  Artifacts saved in  : artifacts/")
        print(f"  Model saved at      : artifacts/model.pkl")
        print(f"  Preprocessor at     : artifacts/preprocessor.pkl")
        print("=" * 60)
        print("\n  Run 'python app.py' to start the web app!")
        print("  Then open http://localhost:5000\n")

    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    main()