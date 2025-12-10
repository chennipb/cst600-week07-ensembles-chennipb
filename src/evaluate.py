"""Evaluation utilities: metrics, cross-validation, plotting."""
import os
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

def compute_metrics(y_true, y_pred, average='macro'):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0)
    report = classification_report(y_true, y_pred, zero_division=0)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'report': report}

def plot_confusion_matrix(cm, class_names, title, fname):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title(title)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    path = os.path.join(FIG_DIR, fname)
    plt.savefig(path)
    plt.show()
    plt.close()
    return path

def cross_val_stability(pipe, X, y, n_splits=5, scoring='f1_macro', random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(pipe, X, y, cv=skf, scoring=scoring, n_jobs=-1)
    return scores.mean(), scores.std()

def staged_metric_for_gb(pipe, X_test, y_test, metric_fn, fname_prefix='gb_staged'):
    """If pipeline ends with a GradientBoostingClassifier, compute metric for each stage."""
    # unwrap preprocessor + estimator
    preproc = pipe.named_steps['preproc']
    gb = pipe.named_steps['gb']
    Xt = preproc.transform(X_test)
    staged_scores = []
    n = 0
    for y_pred in gb.staged_predict(Xt):
        metric_val = metric_fn(y_test, y_pred)
        staged_scores.append(metric_val)
        n += 1
    # plot staged scores
    plt.figure()
    plt.plot(range(1, n+1), staged_scores)
    plt.xlabel('n_estimators')
    plt.ylabel('metric')
    plt.title('Staged metric vs n_estimators')
    outpath = os.path.join(FIG_DIR, f'{fname_prefix}.png')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.show()
    plt.close()
    return outpath
