import os
import pickle
import tempfile
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import tensorflow as tf

class MetricsService:
    @staticmethod
    def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        }

    @staticmethod
    def get_model_size(model) -> int:
        if isinstance(model, tf.keras.Model):
            with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
                temp_path = tmp.name
            try:
                model.save(temp_path)
                return os.path.getsize(temp_path)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        return len(pickle.dumps(model))

    @staticmethod
    def bytes_to_kb(size_bytes: int) -> float:
        return round(size_bytes / 1024, 2)
