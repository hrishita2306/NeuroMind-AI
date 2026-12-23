
import joblib
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from mne.decoding import CSP


def create_csp_svm(n_components=4, C=1.0):
    """
    Create CSP + SVM classification pipeline.
    """

    return Pipeline([
        (
            "csp",
            CSP(
                n_components=n_components,
                reg=None,
                log=True,
                norm_trace=False
            )
        ),
        ("scaler", StandardScaler()),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=C,
                gamma="scale",
                class_weight="balanced"
            )
        )
    ])


def evaluate_model(y_test, predictions):

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro"
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0
        ),
        "predictions": predictions.tolist(),
        "actual_labels": y_test.tolist()
    }


def train_csp_svm(
    X,
    y,
    test_size=0.2,
    random_state=42,
    n_components=4,
    groups=None
):
    """
    Train CSP + SVM on labelled EEG epochs.

    X: (epochs, channels, samples)
    y: class labels
    groups: participant IDs, required for subject-wise evaluation
    """

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)

    if X.ndim != 3:
        raise ValueError(
            "X must have shape (epochs, channels, samples)."
        )

    if len(X) != len(y):
        raise ValueError("X and y lengths do not match.")

    if len(np.unique(y)) < 2:
        raise ValueError("At least two classes are required.")

    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if groups is None:

        # Random trial split: suitable only when the
        # experiment explicitly permits within-subject mixing.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        split_type = "random_trial"

    else:

        groups = np.asarray(groups)

        if len(groups) != len(y):
            raise ValueError("groups and y lengths do not match.")

        if len(np.unique(groups)) < 2:
            raise ValueError(
                "At least two participants are required."
            )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups)
        )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        split_type = "subject_wise"

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "Training split must contain both classes."
        )

    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "Test split must contain both classes."
        )

    model = create_csp_svm(n_components=n_components)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results = evaluate_model(y_test, predictions)

    results["split_type"] = split_type
    results["train_samples"] = len(y_train)
    results["test_samples"] = len(y_test)

    if groups is not None:
        results["train_participants"] = np.unique(
            groups[train_idx]
        ).tolist()

        results["test_participants"] = np.unique(
            groups[test_idx]
        ).tolist()

    return model, results


def save_csp_svm(model, save_path):

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, save_path)

    print(f"CSP + SVM model saved: {save_path}")


def load_csp_svm(model_path):

    return joblib.load(model_path)


def predict_csp_svm(model, X):

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 3:
        raise ValueError(
            "Input must have shape (epochs, channels, samples)."
        )

    if not np.isfinite(X).all():
        raise ValueError("Input contains NaN or infinite values.")

    return model.predict(X)
