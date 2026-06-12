import io
import pandas as pd
from pandas.errors import ParserError

class DataCleaner:
    @staticmethod
    def read_dataset_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
        file_name = filename.lower()
        
        # Check excel signature or extension
        is_xlsx = file_bytes.startswith(b"PK\x03\x04")
        is_xls = file_bytes.startswith(b"\xD0\xCF\x11\xE0")
        if file_name.endswith((".xlsx", ".xls")) or is_xlsx or is_xls:
            return pd.read_excel(io.BytesIO(file_bytes))

        # Encodings to try
        encodings = ["utf-8", "utf-8-sig", "utf-16", "latin1", "cp1252", "iso-8859-1"]
        read_attempts = [
            {"sep": None, "engine": "python"},
            {"sep": ","},
            {"sep": ";"},
            {"sep": "\t"},
            {"sep": "|"},
        ]
        
        last_error = None
        for encoding in encodings:
            for opts in read_attempts:
                try:
                    df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding, **opts)
                    if df.shape[1] > 1:
                        return df
                    last_error = ValueError("Single column - wrong delimiter.")
                except (UnicodeDecodeError, ParserError, ValueError) as e:
                    last_error = e

        raise ValueError(
            "Unable to read the uploaded file. Please verify CSV/Excel format."
        ) from last_error

    @staticmethod
    def clean_df(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        return df
