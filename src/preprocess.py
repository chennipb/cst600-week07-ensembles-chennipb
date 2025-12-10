"""Preprocessing pipeline. For tree models scaling is optional; included for extensibility."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

def build_preprocessor(scale_numerical=False):
    # all features numeric in sklearn breast_cancer dataset
    if scale_numerical:
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
    else:
        numeric_transformer = 'passthrough'

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, slice(0, None))
    ])
    return preprocessor
