import os
import joblib
import pickle
import tensorflow as tf
from app.core.config import settings

class ModelStore:
    @staticmethod
    def get_job_dir(job_id: str) -> str:
        job_dir = os.path.join(settings.MODEL_STORE_PATH, job_id)
        os.makedirs(job_dir, exist_ok=True)
        return job_dir

    @staticmethod
    def save_sklearn_model(job_id: str, model_name: str, pipeline) -> str:
        job_dir = ModelStore.get_job_dir(job_id)
        filename = f"{model_name.replace(' ', '_').lower()}.joblib"
        filepath = os.path.join(job_dir, filename)
        joblib.dump(pipeline, filepath)
        return filepath

    @staticmethod
    def load_sklearn_model(job_id: str, model_name: str):
        job_dir = ModelStore.get_job_dir(job_id)
        filename = f"{model_name.replace(' ', '_').lower()}.joblib"
        filepath = os.path.join(job_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Sklearn model not found: {filepath}")
        return joblib.load(filepath)

    @staticmethod
    def save_tf_model(job_id: str, model: tf.keras.Model) -> str:
        job_dir = ModelStore.get_job_dir(job_id)
        filepath = os.path.join(job_dir, "tf_model.keras")
        model.save(filepath)
        return filepath

    @staticmethod
    def load_tf_model(job_id: str) -> tf.keras.Model:
        job_dir = ModelStore.get_job_dir(job_id)
        filepath = os.path.join(job_dir, "tf_model.keras")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"TF model not found: {filepath}")
        return tf.keras.models.load_model(filepath)

    @staticmethod
    def save_metadata(job_id: str, metadata: dict):
        job_dir = ModelStore.get_job_dir(job_id)
        filepath = os.path.join(job_dir, "metadata.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(metadata, f)

    @staticmethod
    def load_metadata(job_id: str) -> dict:
        job_dir = ModelStore.get_job_dir(job_id)
        filepath = os.path.join(job_dir, "metadata.pkl")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Metadata not found: {filepath}")
        with open(filepath, "rb") as f:
            return pickle.load(f)
