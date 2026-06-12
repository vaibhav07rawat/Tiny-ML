from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from app.core.model_store import ModelStore
from app.services.tflite_service import TFLiteService
import os
import numpy as np

router = APIRouter(prefix="/tinyml", tags=["tinyml"])

@router.get("/download/{job_id}")
async def download_tflite_model(job_id: str, mode: str = Query("dynamic_range")):
    try:
        job_dir = ModelStore.get_job_dir(job_id)
        
        filename = "model_dyn.tflite"
        if mode == "float16":
            filename = "model_f16.tflite"
        elif mode == "int8":
            filename = "model_int8.tflite"
            
        filepath = os.path.join(job_dir, filename)
        
        if not os.path.exists(filepath):
            # If int8 wasn't created, convert it now
            tf_model = ModelStore.load_tf_model(job_id)
            metadata = ModelStore.load_metadata(job_id)
            
            # Simple calibration placeholder
            calib_data = np.random.randn(50, len(metadata["selectedFeatures"])).astype(np.float32)
            
            tflm_bytes = TFLiteService.convert_model(tf_model, mode=mode, X_calibration=calib_data)
            with open(filepath, "wb") as f:
                f.write(tflm_bytes)
                
        return FileResponse(
            filepath,
            media_type="application/octet-stream",
            filename=f"tinyml_model_{mode}.tflite"
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
