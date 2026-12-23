
import joblib
import numpy as np

from pathlib import Path

from scipy.signal import butter, sosfiltfilt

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
    f1_score,
    confusion_matrix,
    classification_report
)

from mne.decoding import CSP


# Ten 4-Hz frequency bands
DEFAULT_BANDS = [
    (0.5, 4),
    (4, 8),
    (8, 12),
    (12, 16),
    (16, 20),
    (20, 24),
    (24, 28),
    (28, 32),
    (32, 36),
    (36, 40)
]


def filter_bank_epochs(X, sfreq, bands=None, order=4):
    """
    Apply a filter bank to EEG epochs.

    Input:
        X: (epochs, channels, samples)

    Output:
        List of filtered arrays, one per frequency band.
    """

    X = np.asarray(X, dtype=np.float64)
    bands = bands or DEFAULT_BANDS

    if X.ndim != 3:
        raise ValueError(
            "X must have shape (epochs, channels, samples)."
        )

    nyquist = sfreq / 2

    filtered_bands = []

    for low, high in bands:

        if low <= 0 or high >= nyquist:
            raise ValueError(
                f"Invalid frequency band: {low}-{high} Hz"
            )

        sos = butter(
            order,
            [low, high],
            btype="bandpass",
            fs=sfreq,
            output="sos"
        )

        filtered = sosfiltfilt(
            sos,
            X,
            axis=-1
        )

        filtered_bands.append(filtered)

    return filtered_bands


class FBCSPClassifier:

    def __init__(
        self,
        bands=None,
        n_components=4,
        C=1.0
    ):

        self.bands = (
            bands if bands is not None
            else DEFAULT_BANDS
        )

        self.n_components = n_components
        self.csps = []

        self.classifier = Pipeline([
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

    def fit(self, X_bands, y):

        y = np.asarray(y)

        if len(X_bands) != len(self.bands):
            raise ValueError(
                "Number of bands does not match configuration."
            )

        self.csps = []
        features = []

        for band_data in X_bands:

            band_data = np.asarray(
                band_data,
                dtype=np.float64
            )

            if band_data.ndim != 3:
                raise ValueError(
                    "Each band must have shape "
                    "(epochs, channels, samples)."
                )

            if len(band_data) != len(y):
                raise ValueError(
                    "Epoch and label counts must match."
                )

            csp = CSP(
                n_components=self.n_components,
                reg=None,
                log=True,
                norm_trace=False
            )

            csp.fit(band_data, y)

            band_features = csp.transform(band_data)

            self.csps.append(csp)
            features.append(band_features)

        combined_features = np.concatenate(
            features,
            axis=1
        )

        self.classifier.fit(combined_features, y)

        return self

    def transform(self, X_bands):

        if len(X_bands) != len(self.csps):
            raise ValueError(
                "Input frequency-band count is incorrect."
            )

        features = []

        for csp, band_data in zip(self.csps, X_bands):

            features.append(
                csp.transform(
                    np.asarray(band_data, dtype=np.float64)
                )
            )

        return np.concatenate(features, axis=1)

    def predict(self, X_bands):

        features = self.transform(X_bands)

        return self.classifier.predict(features)


def train_fbcsp_svm(
    X_bands,
    y,
    test_size=0.2,
    random_state=42,
    groups=None
):

    y = np.asarray(y)

    if len(np.unique(y)) < 2:
        raise ValueError(
            "At least two classes are required."
        )

    n_epochs = len(y)

    for band in X_bands:

        if band.ndim != 3:
            raise ValueError(
                "Each band must have 3 dimensions."
            )

        if len(band) != n_epochs:
            raise ValueError(
                "Epoch and label counts must match."
            )

        if not np.isfinite(band).all():
            raise ValueError(
                "EEG data contains invalid values."
            )

    indices = np.arange(n_epochs)

    if groups is None:

        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        split_type = "random_trial"

    else:

        groups = np.asarray(groups)

        if len(groups) != n_epochs:
            raise ValueError(
                "Group and epoch counts must match."
            )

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
            splitter.split(indices, y, groups)
        )

        split_type = "subject_wise"

    X_train = [
        band[train_idx] for band in X_bands
    ]

    X_test = [
        band[test_idx] for band in X_bands
    ]

    y_train = y[train_idx]
    y_test = y[test_idx]

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "Training data must contain both classes."
        )

    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "Test data must contain both classes."
        )

    model = FBCSPClassifier()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "f1_macro": f1_score(
            y_test,
            predictions,
            average="macro"
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0
        ),
        "split_type": split_type
    }

    if groups is not None:
        results["train_participants"] = np.unique(
            groups[train_idx]
        ).tolist()

        results["test_participants"] = np.unique(
            groups[test_idx]
        ).tolist()

    return model, results


def save_fbcsp_model(model, path):

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, path)


def load_fbcsp_model(path):

    return joblib.load(path)
