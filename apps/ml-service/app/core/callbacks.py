import requests
import tensorflow as tf
from app.core.config import settings
from app.core.job_manager import job_tracker

class NodeProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, job_id: str, total_epochs: int):
        super().__init__()
        self.job_id = job_id
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # Calculate overall progress. Suppose TF training takes up the 60%-90% range of the job
        epoch_num = epoch + 1
        tf_progress = int(60 + (epoch_num / self.total_epochs) * 30)
        
        # Log line
        log_line = f"Epoch {epoch_num}/{self.total_epochs} - loss: {logs.get('loss'):.4f} - accuracy: {logs.get('accuracy'):.4f} - val_loss: {logs.get('val_loss'):.4f} - val_accuracy: {logs.get('val_accuracy'):.4f}"
        
        job_tracker.update_job(
            job_id=self.job_id,
            progress=tf_progress,
            log_line=log_line
        )

        # Send HTTP notification to backend
        payload = {
            "jobId": self.job_id,
            "epoch": epoch_num,
            "loss": float(logs.get("loss", 0.0)),
            "accuracy": float(logs.get("accuracy", 0.0)),
            "valLoss": float(logs.get("val_loss", 0.0)),
            "valAccuracy": float(logs.get("val_accuracy", 0.0)),
            "progress": tf_progress,
            "message": log_line
        }

        try:
            url = f"{settings.NODE_CALLBACK_URL}/training-progress"
            requests.post(url, json=payload, timeout=2)
        except Exception as e:
            # Silent fallback to prevent training failure
            pass
