import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

class DataProcessor:
    @staticmethod
    def detect_columns(df: pd.DataFrame, target_column: str) -> tuple[list[str], list[str], list[str]]:
        feature_columns = [c for c in df.columns if c != target_column]
        numeric_columns = df[feature_columns].select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical_columns = [c for c in feature_columns if c not in numeric_columns]
        return feature_columns, numeric_columns, categorical_columns

    @staticmethod
    def create_preprocessor(numeric_columns: list[str], categorical_columns: list[str], scale_numeric: bool = True) -> ColumnTransformer:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        transformers = []
        if numeric_columns:
            transformers.append(("numeric", Pipeline(numeric_steps), numeric_columns))
        if categorical_columns:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            transformers.append(("categorical", cat_pipe, categorical_columns))

        return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)

    @staticmethod
    def get_preprocessed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
        try:
            names = preprocessor.get_feature_names_out()
            return [n.replace("numeric__", "").replace("categorical__", "") for n in names]
        except Exception:
            return [f"Feature_{i}" for i in range(sum(len(t[2]) for t in preprocessor.transformers_))]
