"""Everything needed to score a transaction, saved as one object."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CategoryEncoder(TransformerMixin, BaseEstimator):
    """Give LightGBM pandas categoricals with the categories seen in training."""

    def fit(self, x: pd.DataFrame, y=None):
        text = x.select_dtypes(exclude="number")
        self.columns_ = list(x.columns)
        self.categories_ = {c: sorted(text[c].dropna().astype(str).unique()) for c in text}
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = x[self.columns_].copy()
        for column, categories in self.categories_.items():
            # Unseen values become missing
            values = out[column].astype(str).where(out[column].notna())
            values = values.where(values.isin(categories))
            out[column] = pd.Categorical(values, categories=categories)
        return out


class FraudModel:
    def __init__(self, preprocessor, classifier, calibrator):
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.calibrator = calibrator

    def raw_scores(self, x: pd.DataFrame):
        return self.classifier.predict_proba(self.preprocessor.transform(x))[:, 1]

    def predict_proba(self, x: pd.DataFrame):
        """Calibrated probability of fraud."""
        return self.calibrator.predict(self.raw_scores(x))
