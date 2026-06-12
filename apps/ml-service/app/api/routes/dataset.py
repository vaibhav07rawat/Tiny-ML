from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from app.services.data_cleaner import DataCleaner
from app.services.data_processor import DataProcessor
import pandas as pd
import json

router = APIRouter(prefix="/dataset", tags=["dataset"])

@router.post("/profile")
async def profile_dataset(
    file: UploadFile = File(...),
    target_column: str = Form(None)
):
    try:
        content = await file.read()
        df = DataCleaner.read_dataset_bytes(content, file.filename)
        df_clean = DataCleaner.clean_df(df)
        
        row_count, col_count = df_clean.shape
        columns = df_clean.columns.tolist()
        
        # Check targets
        if target_column and target_column not in columns:
            raise HTTPException(status_code=400, detail=f"Target column '{target_column}' not found in dataset.")
            
        feat_cols, num_cols, cat_cols = DataProcessor.detect_columns(df_clean, target_column)
        
        # Build Schema Details
        schema = []
        for col in columns:
            series = df_clean[col]
            dtype = "numeric" if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series) else "categorical"
            unique_count = int(series.dropna().nunique())
            nullable = bool(series.isnull().any())
            
            schema.append({
                "name": col,
                "dtype": dtype,
                "unique_count": unique_count,
                "nullable": nullable,
                "unique_values": sorted([str(v) for v in series.dropna().unique()[:15]]) if dtype == "categorical" else []
            })
            
        # Get head summary
        preview_rows = df_clean.head(10).fillna("").to_dict(orient="records")
        describe_stats = df_clean.describe(include="all").fillna("").to_dict()
        
        return {
            "name": file.filename,
            "rowCount": row_count,
            "columnCount": col_count,
            "targetColumn": target_column,
            "featureColumns": feat_cols,
            "numericColumns": num_cols,
            "categoricalColumns": cat_cols,
            "schema": schema,
            "preview": preview_rows,
            "statistics": describe_stats
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
