import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
import tensorflow as tf
from app.services.classification import ClassificationService
from app.services.data_processor import DataProcessor
from app.services.tensorflow_service import TensorFlowService
from app.core.config import settings

class CrossValidationService:
    @staticmethod
    def run_cross_validation(
        X: pd.DataFrame,
        y: np.ndarray,
        classes: list,
        numeric_columns: list[str],
        categorical_columns: list[str]
    ) -> list[dict]:
        class_counts = pd.Series(y).value_counts()
        n_splits = int(min(5, class_counts.min()))
        if n_splits < 2:
            return []

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=settings.RANDOM_STATE)
        results = []

        # 1. Evaluate Sklearn pipelines
        sklearn_models = ClassificationService.create_sklearn_models(numeric_columns, categorical_columns)
        for name, pipeline in sklearn_models.items():
            scores = cross_val_score(pipeline, X, y, cv=skf, scoring="accuracy")
            results.append(CrossValidationService._format_cv_row(name, scores))

        # 2. Evaluate TensorFlow Model
        tf_scores = []
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            preprocessor = DataProcessor.create_preprocessor(numeric_columns, categorical_columns, scale_numeric=True)
            X_tr_p = preprocessor.fit_transform(X_tr).astype(np.float32)
            X_te_p = preprocessor.transform(X_te).astype(np.float32)

            tf_model = TensorFlowService.build_tensorflow_model(X_tr_p.shape[1], len(classes))
            early_stop = tf.keras.callbacks.EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
            tf_model.fit(X_tr_p, y_tr, epochs=40, batch_size=32, verbose=0, callbacks=[early_stop])
            
            fold_preds = np.argmax(tf_model.predict(X_te_p, verbose=0), axis=1)
            tf_scores.append(float(accuracy_score(y_te, fold_preds)))

        results.append(CrossValidationService._format_cv_row("TensorFlow Neural Network", np.array(tf_scores)))
        return results

    @staticmethod
    def _format_cv_row(name: str, scores: np.ndarray) -> dict:
        row = {"model": name}
        folds = []
        for i in range(5):
            val = float(scores[i]) if i < len(scores) else None
            folds.append(val)
        row["folds"] = folds
        row["average"] = float(scores.mean())
        return row
