from fastapi import APIRouter, HTTPException
from app.core.model_store import ModelStore
from app.services.feature_engineer import FeatureEngineerService

router = APIRouter(prefix="/features", tags=["features"])

@router.get("/importance/{job_id}")
async def get_feature_importance(job_id: str):
    try:
        # Load RF model
        rf_pipeline = ModelStore.load_sklearn_model(job_id, "Random Forest")
        metadata = ModelStore.load_metadata(job_id)
        
        orig_cols = metadata["featureColumns"]
        importances = FeatureEngineerService.aggregate_feature_importance(rf_pipeline, orig_cols)
        
        return {
            "jobId": job_id,
            "importances": importances
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
