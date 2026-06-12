import pandas as pd
from sklearn.pipeline import Pipeline

class FeatureEngineerService:
    @staticmethod
    def aggregate_feature_importance(model_pipeline: Pipeline, original_feature_columns: list[str]) -> list[dict]:
        importances = model_pipeline.named_steps["model"].feature_importances_
        try:
            names = model_pipeline.named_steps["preprocessor"].get_feature_names_out()
            names = [n.replace("numeric__", "").replace("categorical__", "") for n in names]
        except Exception:
            names = [f"Feature_{i}" for i in range(len(importances))]

        rows = []
        for name, imp in zip(names, importances):
            matched = next(
                (f for f in original_feature_columns if name == f or name.startswith(f + "_")),
                name,
            )
            rows.append({"feature": matched, "importance": float(imp)})

        df_agg = pd.DataFrame(rows).groupby("feature", as_index=False)["importance"].sum()
        df_agg = df_agg.sort_values("importance", ascending=False)
        return df_agg.to_dict(orient="records")
