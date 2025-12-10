"""Bagging implementation using DecisionTreeClassifier as base estimator."""
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

def build_bagging(preprocessor, random_state=42, n_estimators=50, max_depth=5, oob_score=True):
    base = DecisionTreeClassifier(random_state=random_state, max_depth=max_depth)
    
    # NEW API: use estimator=
    bag = BaggingClassifier(
        estimator=base,
        n_estimators=n_estimators,
        bootstrap=True,
        oob_score=oob_score,
        n_jobs=-1,
        random_state=random_state
    )
    
    pipe = Pipeline(steps=[
        ('preproc', preprocessor),
        ('bag', bag)
    ])
    return pipe
