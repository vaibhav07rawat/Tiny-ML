from fastapi import APIRouter, BackgroundTasks, HTTPException, Body
from app.core.job_manager import job_tracker
from app.core.config import settings
from app.core.model_store import ModelStore
from app.core.callbacks import NodeProgressCallback
from app.services.data_cleaner import DataCleaner
from app.services.data_processor import DataProcessor
from app.services.feature_selector import EnsembleFeatureSelector, find_best_k
from app.services.classification import ClassificationService
from app.services.tensorflow_service import TensorFlowService
from app.services.tflite_service import TFLiteService
from app.services.metrics_service import MetricsService
from app.services.cross_validation import CrossValidationService
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import requests
import time
import os

router = APIRouter(prefix="/training", tags=["training"])

def run_training_pipeline(job_id: str, file_path: str, target_column: str, hyperparams: dict = None):
    try:
        job_tracker.update_job(job_id, status="RUNNING", progress=5, log_line="Loading dataset...")
        
        # Load dataset
        df = pd.read_csv(file_path)
        df_clean = DataCleaner.clean_df(df)
        
        # Target validation
        target = df_clean[target_column].copy()
        valid_idx = target.notna()
        df_clean = df_clean[valid_idx]
        y_str = df_clean[target_column].astype(str).values
        
        le = LabelEncoder()
        y = le.fit_transform(y_str)
        classes = le.classes_.tolist()
        
        feat_cols, num_cols, cat_cols = DataProcessor.detect_columns(df_clean, target_column)
        X = df_clean[feat_cols]
        
        job_tracker.update_job(job_id, progress=10, log_line="Splitting train/test sets...")
        
        # Split train/test
        class_counts = pd.Series(y).value_counts()
        stratify = y if len(class_counts) > 1 and class_counts.min() >= 2 else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=settings.RANDOM_STATE, stratify=stratify
        )
        
        job_tracker.update_job(job_id, progress=15, log_line="Fitting feature preprocessors...")
        
        # Preprocessing
        pre_for_fs = DataProcessor.create_preprocessor(num_cols, cat_cols, scale_numeric=True)
        X_train_enc_np = pre_for_fs.fit_transform(X_train)
        X_test_enc_np = pre_for_fs.transform(X_test)
        
        enc_feature_names = DataProcessor.get_preprocessed_feature_names(pre_for_fs)
        X_train_enc = pd.DataFrame(X_train_enc_np, columns=enc_feature_names)
        X_test_enc = pd.DataFrame(X_test_enc_np, columns=enc_feature_names)
        
        job_tracker.update_job(job_id, progress=20, log_line="Running Ensemble Feature Selection...")
        
        # Feature selection
        n_enc = len(enc_feature_names)
        candidate_k = sorted(set([
            max(1, int(n_enc * f)) for f in [0.3, 0.5, 0.7, 1.0]
        ] + [min(5, n_enc), min(10, n_enc)]))
        candidate_k = [k for k in candidate_k if k <= n_enc]
        
        selector = EnsembleFeatureSelector(random_state=settings.RANDOM_STATE)
        selector.fit(X_train_enc, y_train)
        
        best_k, k_scores = find_best_k(
            X_train_enc, y_train, selector,
            candidate_k=[k for k in candidate_k if k >= 2],
            random_state=settings.RANDOM_STATE
        )
        selector.n_features = best_k
        selector.selected_features_ = selector.scores_.head(best_k).index.tolist()
        
        selected_features = selector.selected_features_
        X_train_sel = X_train_enc[selected_features].values.astype(np.float32)
        X_test_sel = X_test_enc[selected_features].values.astype(np.float32)
        
        job_tracker.update_job(job_id, progress=35, log_line=f"Optimal features: {best_k} selected. Training classification models...")
        
        # Sklearn models
        sklearn_models = ClassificationService.create_sklearn_models(num_cols, cat_cols)
        trained_models = {}
        metrics_rows = []
        
        for name, pipeline in sklearn_models.items():
            job_tracker.update_job(job_id, log_line=f"Training model: {name}")
            t_start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            elapsed = time.perf_counter() - t_start
            y_pred = pipeline.predict(X_test)
            
            metrics = MetricsService.compute_all_metrics(y_test, y_pred)
            model_size = MetricsService.get_model_size(pipeline)
            metrics_rows.append({
                "model": name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "trainingTime": elapsed,
                "modelSize": MetricsService.bytes_to_kb(model_size)
            })
            ModelStore.save_sklearn_model(job_id, name, pipeline)
            
        job_tracker.update_job(job_id, progress=60, log_line="Sklearn models complete. Compiling TensorFlow neural network...")
        
        # TensorFlow NN
        tf_preprocessor = DataProcessor.create_preprocessor(num_cols, cat_cols, scale_numeric=True)
        # Fit on selected features
        X_train_tf_input = tf_preprocessor.fit_transform(X_train[num_cols + cat_cols])
        # Find index mappings of selected features
        # For simplicity, fit TF on full preprocessed space or build dynamic model on selected
        # Let's align selected features mapping:
        tf_scaler_sel = DataProcessor.create_preprocessor(num_cols, cat_cols, scale_numeric=True)
        X_tr_tf_sel_np = tf_scaler_sel.fit_transform(X_train)
        X_tr_tf_sel = pd.DataFrame(X_tr_tf_sel_np, columns=enc_feature_names)[selected_features].values.astype(np.float32)
        X_te_tf_sel = pd.DataFrame(tf_scaler_sel.transform(X_test), columns=enc_feature_names)[selected_features].values.astype(np.float32)
        
        tf_model = TensorFlowService.build_tensorflow_model(best_k, len(classes))
        
        early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        # Use our progress callbacks that hits Node API
        node_cb = NodeProgressCallback(job_id, settings.MAX_EPOCHS)
        
        tf_start = time.perf_counter()
        tf_model.fit(
            X_tr_tf_sel, y_train,
            validation_data=(X_te_tf_sel, y_test),
            epochs=settings.MAX_EPOCHS,
            batch_size=32,
            callbacks=[early_stop, node_cb],
            verbose=0
        )
        tf_time = time.perf_counter() - tf_start
        
        tf_proba = tf_model.predict(X_te_tf_sel, verbose=0)
        tf_preds = np.argmax(tf_proba, axis=1)
        
        tf_metrics = MetricsService.compute_all_metrics(y_test, tf_preds)
        tf_model_size = MetricsService.get_model_size(tf_model)
        metrics_rows.append({
            "model": "TensorFlow Neural Network",
            "accuracy": tf_metrics["accuracy"],
            "precision": tf_metrics["precision"],
            "recall": tf_metrics["recall"],
            "f1": tf_metrics["f1"],
            "trainingTime": tf_time,
            "modelSize": MetricsService.bytes_to_kb(tf_model_size)
        })
        ModelStore.save_tf_model(job_id, tf_model)
        
        job_tracker.update_job(job_id, progress=90, log_line="Converting models to TinyML TFLite formats...")
        
        # TinyML Conversion (Dynamic range quantization)
        tflite_dyn = TFLiteService.convert_model(tf_model, mode="dynamic_range")
        tflite_dyn_acc, _ = TFLiteService.evaluate_tflite_model(tflite_dyn, X_te_tf_sel, y_test)
        
        # Save TFLite binary
        job_dir = ModelStore.get_job_dir(job_id)
        with open(os.path.join(job_dir, "model_dyn.tflite"), "wb") as f:
            f.write(tflite_dyn)
            
        # Float16 Quantization
        tflite_f16 = TFLiteService.convert_model(tf_model, mode="float16")
        tflite_f16_acc, _ = TFLiteService.evaluate_tflite_model(tflite_f16, X_te_tf_sel, y_test)
        with open(os.path.join(job_dir, "model_f16.tflite"), "wb") as f:
            f.write(tflite_f16)

        job_tracker.update_job(job_id, progress=95, log_line="Performing cross validation...")
        
        # Cross Validation
        cv_results = CrossValidationService.run_cross_validation(X, y, classes, num_cols, cat_cols)
        
        # Metadata packages
        metadata = {
            "targetColumn": target_column,
            "featureColumns": feat_cols,
            "numericColumns": num_cols,
            "categoricalColumns": cat_cols,
            "selectedFeatures": selected_features,
            "classes": classes,
            "preprocessor": pre_for_fs,
            "tfPreprocessor": tf_scaler_sel,
            "metrics": metrics_rows,
            "tinyml": {
                "tfSize": MetricsService.bytes_to_kb(tf_model_size),
                "tfliteDynSize": MetricsService.bytes_to_kb(len(tflite_dyn)),
                "tfliteDynAcc": tflite_dyn_acc,
                "tfliteF16Size": MetricsService.bytes_to_kb(len(tflite_f16)),
                "tfliteF16Acc": tflite_f16_acc
            },
            "cv": cv_results
        }
        ModelStore.save_metadata(job_id, metadata)
        
        job_tracker.update_job(job_id, status="COMPLETE", progress=100, log_line="Job completed successfully.", metrics=metadata)
        
        # Trigger HTTP notification on completion
        requests.post(
            f"{settings.NODE_CALLBACK_URL}/training-complete",
            json={
                "jobId": job_id,
                "status": "COMPLETE",
                "metrics": metadata
            },
            timeout=5
        )
    except Exception as e:
        error_msg = str(e)
        job_tracker.update_job(job_id, status="FAILED", error=error_msg, log_line=f"Job failed with error: {error_msg}")
        try:
            requests.post(
                f"{settings.NODE_CALLBACK_URL}/training-complete",
                json={
                    "jobId": job_id,
                    "status": "FAILED",
                    "error": error_msg
                },
                timeout=5
            )
        except Exception:
            pass

@router.post("/train")
async def start_training(
    background_tasks: BackgroundTasks,
    jobId: str = Body(...),
    filePath: str = Body(...),
    targetColumn: str = Body(...),
    hyperparams: dict = Body(None)
):
    job_tracker.create_job(jobId)
    background_tasks.add_task(run_training_pipeline, jobId, filePath, targetColumn, hyperparams)
    return {"jobId": jobId, "status": "PENDING"}

@router.get("/status/{job_id}")
async def get_status(job_id: str):
    job = job_tracker.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return job
