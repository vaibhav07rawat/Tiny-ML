from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from app.services.data_processor import DataProcessor
from app.core.config import settings

class ClassificationService:
    @staticmethod
    def create_sklearn_models(numeric_columns: list[str], categorical_columns: list[str]) -> dict[str, Pipeline]:
        scaled_pre = DataProcessor.create_preprocessor(numeric_columns, categorical_columns, scale_numeric=True)
        unscaled_pre = DataProcessor.create_preprocessor(numeric_columns, categorical_columns, scale_numeric=False)

        return {
            "Logistic Regression": Pipeline([
                ("preprocessor", scaled_pre),
                ("model", LogisticRegression(max_iter=1000, random_state=settings.RANDOM_STATE)),
            ]),
            "Decision Tree": Pipeline([
                ("preprocessor", unscaled_pre),
                ("model", DecisionTreeClassifier(random_state=settings.RANDOM_STATE)),
            ]),
            "Random Forest": Pipeline([
                ("preprocessor", unscaled_pre),
                ("model", RandomForestClassifier(n_estimators=200, random_state=settings.RANDOM_STATE, n_jobs=-1)),
            ]),
            "Gradient Boosting": Pipeline([
                ("preprocessor", unscaled_pre),
                ("model", GradientBoostingClassifier(n_estimators=150, random_state=settings.RANDOM_STATE)),
            ]),
            "SVM": Pipeline([
                ("preprocessor", scaled_pre),
                ("model", CalibratedClassifierCV(SVC(kernel="rbf", random_state=settings.RANDOM_STATE), cv=3)),
            ]),
            "Naive Bayes": Pipeline([
                ("preprocessor", scaled_pre),
                ("model", GaussianNB()),
            ]),
        }
