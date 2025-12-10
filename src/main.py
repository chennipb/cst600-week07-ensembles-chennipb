"""Main script to train baseline tree, bagging, boosting and evaluate them."""
from data_load import load_data, RANDOM_STATE
from preprocess import build_preprocessor
from base_tree import build_base_tree
from bagging import build_bagging
from boosting import build_gb
from evaluate import compute_metrics, plot_confusion_matrix, cross_val_stability, staged_metric_for_gb, FIG_DIR
import numpy as np
from sklearn.metrics import confusion_matrix

def print_metrics(name, metrics):
    print(f"=== {name} ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision']:.4f}")
    print(f"Recall (macro): {metrics['recall']:.4f}")
    print(f"F1 (macro): {metrics['f1']:.4f}")
    print(metrics['report'])

def run_all():
    X_train, X_test, y_train, y_test, feature_names, class_names = load_data()
    preproc = build_preprocessor(scale_numerical=False)

    # Baseline Decision Tree
    tree_pipe = build_base_tree(preproc, random_state=RANDOM_STATE, max_depth=5)
    tree_pipe.fit(X_train, y_train)
    y_pred_tree = tree_pipe.predict(X_test)
    metrics_tree = compute_metrics(y_test, y_pred_tree)
    print_metrics('Decision Tree (baseline)', metrics_tree)
    cm = confusion_matrix(y_test, y_pred_tree)
    path = plot_confusion_matrix(cm, class_names, 'Decision Tree Confusion Matrix', 'cm_tree.png')
    print("Saved CM:", path)

    # Bagging
    bag_pipe = build_bagging(preproc, random_state=RANDOM_STATE, n_estimators=50, max_depth=5)
    bag_pipe.fit(X_train, y_train)
    y_pred_bag = bag_pipe.predict(X_test)
    metrics_bag = compute_metrics(y_test, y_pred_bag)
    print_metrics('Bagging (50 trees)', metrics_bag)
    cm = confusion_matrix(y_test, y_pred_bag)
    path = plot_confusion_matrix(cm, class_names, 'Bagging Confusion Matrix', 'cm_bag.png')
    print("Saved CM:", path)

    # Boosting (Gradient Boosting)
    gb_pipe = build_gb(preproc, random_state=RANDOM_STATE, n_estimators=100, learning_rate=0.1, max_depth=3)
    gb_pipe.fit(X_train, y_train)
    y_pred_gb = gb_pipe.predict(X_test)
    metrics_gb = compute_metrics(y_test, y_pred_gb)
    print_metrics('Gradient Boosting', metrics_gb)
    cm = confusion_matrix(y_test, y_pred_gb)
    path = plot_confusion_matrix(cm, class_names, 'Gradient Boosting Confusion Matrix', 'cm_gb.png')
    print("Saved CM:", path)

    # Cross-val stability (on training set)
    from data_load import load_data as load_for_cv
    X_train_cv, _, y_train_cv, _, _, _ = load_for_cv(test_size=0.0) if False else (X_train, None, y_train, None, None, None)
    # We will use X_train,y_train (already available)
    for name, pipe in [('DecisionTree', tree_pipe), ('Bagging', bag_pipe), ('GradientBoosting', gb_pipe)]:
        mean_score, std_score = cross_val_stability(pipe, X_train, y_train, n_splits=5)
        print(f"{name} CV F1_macro: mean={mean_score:.4f}, std={std_score:.4f}")

    # Staged metric plot for gradient boosting
    def f1_macro(y_true, y_pred):
        from sklearn.metrics import f1_score
        return f1_score(y_true, y_pred, average='macro', zero_division=0)
    staged_path = staged_metric_for_gb(gb_pipe, X_test, y_test, f1_macro, fname_prefix='gb_staged')
    print("Saved staged metric plot:", staged_path)

if __name__ == "__main__":
    run_all()
