from fastapi import APIRouter, HTTPException, Body
from app.core.model_store import ModelStore
from app.services.explainability import ExplainabilityService
import pandas as pd
import numpy as np

router = APIRouter(prefix="/prediction", tags=["prediction"])

@router.post("/predict")
async def predict(
    jobId: str = Body(...),
    modelName: str = Body(...),
    inputData: dict = Body(...)
):
    try:
        # Load metadata
        metadata = ModelStore.load_metadata(jobId)
        feat_cols = metadata["featureColumns"]
        classes = metadata["classes"]
        selected_feats = metadata["selectedFeatures"]
        
        # Format input row
        input_df = pd.DataFrame([inputData], columns=feat_cols)
        
        probabilities = None
        predicted_idx = 0
        
        if modelName == "TensorFlow Neural Network":
            # Load TF model
            tf_model = ModelStore.load_tf_model(jobId)
            tf_scaler = metadata["tfPreprocessor"]
            preprocessor = metadata["preprocessor"]
            
            # Preprocess features
            X_enc_np = preprocessor.transform(input_df)
            X_enc = pd.DataFrame(X_enc_np, columns=preprocessor.get_feature_names_out())
            
            # Extract names aligned
            clean_names = [n.replace("numeric__", "").replace("categorical__", "") for n in X_enc.columns]
            X_enc.columns = clean_names
            
            X_sel = X_enc[selected_feats].fillna(0).values.astype(np.float32)
            X_tf = tf_scaler.transform(X_sel).astype(np.float32)
            
            tf_proba = tf_model.predict(X_tf, verbose=0)[0]
            probabilities = [float(p) for p in tf_proba]
            predicted_idx = int(np.argmax(tf_proba))
        else:
            # Load Sklearn pipeline
            pipeline = ModelStore.load_sklearn_model(jobId, modelName)
            
            if hasattr(pipeline, "predict_proba"):
                proba = pipeline.predict_proba(input_df)[0]
                probabilities = [float(p) for p in proba]
                predicted_idx = int(np.argmax(proba))
            else:
                pred = int(pipeline.predict(input_df)[0])
                probabilities = [0.0] * len(classes)
                probabilities[pred] = 1.0
                predicted_idx = pred
                
        predicted_class = classes[predicted_idx]
        confidence = float(probabilities[predicted_idx])
        
        # Local explainability
        # Fetch internal model to explain (e.g. model step of pipeline)
        attributions = []
        try:
            if modelName != "TensorFlow Neural Network":
                inner_model = ModelStore.load_sklearn_model(jobId, modelName).named_steps["model"]
                explanation = ExplainabilityService.explain_prediction(inner_model, input_df, selected_feats, modelName)
                attributions = explanation["attributions"]
        except Exception:
            pass
            
        return {
            "predictedClass": predicted_class,
            "confidence": confidence,
            "probabilities": {classes[i]: probabilities[i] for i in range(len(classes))},
            "attributions": attributions
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
