"""Gradient boosting (sklearn) implementation and optional staged metric plotting."""
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

def build_gb(preprocessor, random_state=42, n_estimators=100, learning_rate=0.1, max_depth=3):
    gb = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state
    )
    pipe = Pipeline(steps=[
        ('preproc', preprocessor),
        ('gb', gb)
    ])
    return pipe
