import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.feature_selection import RFE, SelectFromModel, chi2, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

class EnsembleFeatureSelector:
    def __init__(self, n_features: int | None = None, random_state: int = 42):
        self.n_features = n_features
        self.random_state = random_state
        self.scores_: pd.Series | None = None
        self.selected_features_: list[str] = []
        self.method_scores_: dict[str, pd.Series] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EnsembleFeatureSelector":
        scores = defaultdict(float)
        n = len(X.columns)
        y_series = pd.Series(y, index=X.index)

        def _rank(series: pd.Series) -> pd.Series:
            ordered = series.reindex(X.columns).fillna(0).sort_values(ascending=False)
            ranks = {feat: 1.0 / (r + 1) for r, feat in enumerate(ordered.index)}
            return pd.Series(ranks)

        # 1. Pearson
        try:
            pearson = X.corrwith(y_series).abs()
            self.method_scores_["Pearson"] = pearson
            for feat, v in _rank(pearson).items():
                scores[feat] += v
        except Exception:
            pass

        # 2. Spearman
        try:
            spearman = pd.Series({
                col: abs(X[col].corr(y_series, method="spearman"))
                for col in X.columns
            })
            self.method_scores_["Spearman"] = spearman
            for feat, v in _rank(spearman).items():
                scores[feat] += v
        except Exception:
            pass

        # 3. ANOVA F
        try:
            f_vals, _ = f_classif(X.fillna(0), y)
            anova = pd.Series(np.nan_to_num(f_vals, nan=0.0), index=X.columns)
            self.method_scores_["ANOVA_F"] = anova
            for feat, v in _rank(anova).items():
                scores[feat] += v
        except Exception:
            pass

        # 4. Mutual Info
        try:
            mi = mutual_info_classif(X.fillna(0), y, random_state=self.random_state)
            mi_series = pd.Series(mi, index=X.columns)
            self.method_scores_["Mutual_Info"] = mi_series
            for feat, v in _rank(mi_series).items():
                scores[feat] += v
        except Exception:
            pass

        # 5. Chi-square
        try:
            X_chi = X.copy().fillna(0)
            for col in X_chi.columns:
                if X_chi[col].min() < 0:
                    X_chi[col] -= X_chi[col].min()
            chi_vals, _ = chi2(X_chi, y)
            chi_series = pd.Series(np.nan_to_num(chi_vals, nan=0.0), index=X.columns)
            self.method_scores_["Chi2"] = chi_series
            for feat, v in _rank(chi_series).items():
                scores[feat] += v
        except Exception:
            pass

        # 6. RF Importance
        try:
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1)
            rf.fit(X.fillna(0), y)
            rf_imp = pd.Series(rf.feature_importances_, index=X.columns)
            self.method_scores_["RF_Importance"] = rf_imp
            for feat, v in _rank(rf_imp).items():
                scores[feat] += v
        except Exception:
            pass

        # 7. GB Importance
        try:
            gb = GradientBoostingClassifier(n_estimators=100, random_state=self.random_state)
            gb.fit(X.fillna(0), y)
            gb_imp = pd.Series(gb.feature_importances_, index=X.columns)
            self.method_scores_["GB_Importance"] = gb_imp
            for feat, v in _rank(gb_imp).items():
                scores[feat] += v
        except Exception:
            pass

        # 8. L1 Logistic Regression
        try:
            lr = LogisticRegression(
                penalty="l1", solver="liblinear", C=0.1,
                max_iter=1000, random_state=self.random_state
            )
            lr.fit(X.fillna(0), y)
            coef = np.abs(lr.coef_).max(axis=0)
            lr_series = pd.Series(coef, index=X.columns)
            self.method_scores_["L1_LR"] = lr_series
            for feat, v in _rank(lr_series).items():
                scores[feat] += v
        except Exception:
            pass

        # 9. RFE RF
        try:
            rfe_rf = RandomForestClassifier(n_estimators=50, random_state=self.random_state, n_jobs=-1)
            rfe = RFE(rfe_rf, n_features_to_select=max(1, n // 2), step=1)
            rfe.fit(X.fillna(0), y)
            rfe_series = pd.Series((1.0 / rfe.ranking_).astype(float), index=X.columns)
            self.method_scores_["RFE_RF"] = rfe_series
            for feat, v in _rank(rfe_series).items():
                scores[feat] += v
        except Exception:
            pass

        # 10. SelectFromModel GB
        try:
            sfm_gb = GradientBoostingClassifier(n_estimators=50, random_state=self.random_state)
            sfm = SelectFromModel(sfm_gb, threshold="mean")
            sfm.fit(X.fillna(0), y)
            sfm_mask = sfm.get_support()
            sfm_series = pd.Series(sfm_mask.astype(float), index=X.columns)
            self.method_scores_["SFM_GB"] = sfm_series
            for feat, v in _rank(sfm_series).items():
                scores[feat] += v
        except Exception:
            pass

        raw = pd.Series(scores).reindex(X.columns).fillna(0)
        max_val = raw.max()
        self.scores_ = (raw / max_val) if max_val > 0 else raw
        self.scores_ = self.scores_.sort_values(ascending=False)

        k = self.n_features if self.n_features is not None else len(X.columns)
        k = min(max(1, int(k)), len(X.columns))
        self.selected_features_ = self.scores_.head(k).index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_features_]

def find_best_k(
    X_enc: pd.DataFrame,
    y: np.ndarray,
    selector: EnsembleFeatureSelector,
    candidate_k: list[int],
    n_splits: int = 3,
    random_state: int = 42
) -> tuple[int, dict[int, float]]:
    results: dict[int, float] = {}
    ranked = selector.scores_.index.tolist()
    
    # Stratified split count validation
    class_counts = pd.Series(y).value_counts()
    actual_splits = int(min(n_splits, class_counts.min()))
    if actual_splits < 2:
        return len(ranked), {}

    skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)

    for k in candidate_k:
        feats = ranked[:k]
        if not feats:
            continue
        X_sub = X_enc[feats].fillna(0)
        model = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
        scores = cross_val_score(model, X_sub, y, cv=skf, scoring="accuracy")
        results[k] = float(scores.mean())

    best_k = max(results, key=results.get) if results else len(ranked)
    return best_k, results
