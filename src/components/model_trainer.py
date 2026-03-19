import os
import sys
import numpy as np
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from src.utils.logger import logging
from src.utils.exception import CustomException
from src.utils.utils import save_object, evaluate_models, get_best_model


# ─────────────────────────────────────────────
# Configuration — model save path
# ─────────────────────────────────────────────
@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join(
        "artifacts", "model.pkl"
    )
    expected_accuracy: float = 0.60  # minimum acceptable accuracy


# ─────────────────────────────────────────────
# Model Trainer Class
# ─────────────────────────────────────────────
class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array: np.ndarray, test_array: np.ndarray):
        """
        Trains multiple models, selects the best one,
        evaluates it, and saves it as model.pkl.

        Args:
            train_array (np.ndarray): transformed train data
            test_array  (np.ndarray): transformed test data

        Returns:
            accuracy score (float) of best model on test set
        """
        try:
            logging.info("Model Training started")

            # ── Step 1: Split features and target ──
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test,  y_test  = test_array[:, :-1],  test_array[:, -1]

            logging.info(
                f"X_train: {X_train.shape} | y_train: {y_train.shape}"
            )
            logging.info(
                f"X_test : {X_test.shape}  | y_test : {y_test.shape}"
            )

            # ── Step 2: Define all models ──
            models = {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    random_state=42
                ),
                "Decision Tree": DecisionTreeClassifier(
                    random_state=42
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                ),
                "Gradient Boosting": GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=42
                ),
                "AdaBoost": AdaBoostClassifier(
                    n_estimators=100,
                    random_state=42
                ),
                "K-Nearest Neighbors": KNeighborsClassifier(
                    n_neighbors=5
                ),
                "XGBoost": XGBClassifier(
                    n_estimators=100,
                    random_state=42,
                    eval_metric="logloss",
                    use_label_encoder=False
                ),
            }

            # ── Step 3: Evaluate all models ──
            logging.info("Evaluating all models...")
            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models
            )

            # ── Step 4: Print model report ──
            logging.info("=" * 50)
            logging.info("Model Evaluation Report:")
            for model_name, score in model_report.items():
                logging.info(f"  {model_name:<25} → Accuracy: {score:.4f}")
            logging.info("=" * 50)

            # ── Step 5: Get best model ──
            best_model_name, best_model_score = get_best_model(model_report)

            logging.info(
                f"Best Model: {best_model_name} | "
                f"Test Accuracy: {best_model_score:.4f}"
            )

            # ── Step 6: Check minimum accuracy threshold ──
            if best_model_score < self.model_trainer_config.expected_accuracy:
                raise CustomException(
                    f"No model met the minimum accuracy of "
                    f"{self.model_trainer_config.expected_accuracy}. "
                    f"Best was {best_model_name} with {best_model_score:.4f}",
                    sys
                )

            # ── Step 7: Retrain best model on full train data ──
            best_model = models[best_model_name]
            best_model.fit(X_train, y_train)

            # ── Step 8: Final evaluation on test set ──
            y_pred = best_model.predict(X_test)

            accuracy  = accuracy_score(y_test, y_pred)
            roc_auc   = roc_auc_score(y_test, y_pred)
            conf_mat  = confusion_matrix(y_test, y_pred)
            cls_report = classification_report(y_test, y_pred)

            logging.info(f"\n{'='*50}")
            logging.info(f"Final Model     : {best_model_name}")
            logging.info(f"Test Accuracy   : {accuracy:.4f}")
            logging.info(f"ROC-AUC Score   : {roc_auc:.4f}")
            logging.info(f"Confusion Matrix:\n{conf_mat}")
            logging.info(f"Classification Report:\n{cls_report}")
            logging.info(f"{'='*50}")

            # ── Step 9: Save best model ──
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )
            logging.info(
                f"Model saved at: "
                f"{self.model_trainer_config.trained_model_file_path}"
            )

            logging.info("Model Training completed successfully")

            return accuracy

        except Exception as e:
            raise CustomException(e, sys)


# ─────────────────────────────────────────────
# Run standalone test
# python -m src.components.model_trainer
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion
    from src.components.data_transformation import DataTransformation

    # Step 1: Ingest data
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    # Step 2: Transform data
    transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = \
        transformation.initiate_data_transformation(train_path, test_path)

    # Step 3: Train model
    trainer = ModelTrainer()
    accuracy = trainer.initiate_model_trainer(train_arr, test_arr)

    print(f"\nBest Model Test Accuracy: {accuracy:.4f}")