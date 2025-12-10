"""Train and evaluate the baseline Decision Tree model."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

def build_base_tree(preprocessor, random_state=42, max_depth=5):
    """
    Build a pipeline with DecisionTreeClassifier.
    We pick a modest max_depth to intentionally expose variance.
    """
    tree = DecisionTreeClassifier(random_state=random_state, max_depth=max_depth)
    pipe = Pipeline(steps=[
        ('preproc', preprocessor),
        ('clf', tree)
    ])
    return pipe
