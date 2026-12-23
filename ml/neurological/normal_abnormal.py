
import numpy as np
import joblib

from scipy.signal import welch

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


FREQUENCY_BANDS = [
    (0.5, 4),   # Delta
    (4, 8),     # Theta
    (8, 13),    # Alpha
    (13, 30),   # Beta
    (30, 40)    # Gamma
]


def extract_eeg_features(
    X,
    sampling_frequency,
    bands=FREQUENCY_BANDS
):
    """
    Extract features from epoched EEG.

    Input shape:
        (epochs, channels, samples)

    Output shape:
        (epochs, features)
    """

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 3:
        raise ValueError(
            "X must have shape (epochs, channels, samples)."
        )

    all_features = []

    for epoch in X:

        channel_features = []

        for channel_signal in epoch:

            # Basic time-domain features
            channel_features.extend([
                np.mean(channel_signal),
                np.std(channel_signal),
                np.sqrt(np.mean(channel_signal ** 2))
            ])

            # Frequency-domain features
            frequencies, psd = welch(
                channel_signal,
                fs=sampling_frequency,
                nperseg=min(
                    256,
                    len(channel_signal)
                )
            )

            for low, high in bands:

                mask = (
                    (frequencies >= low) &
                    (frequencies < high)
                )

                if np.any(mask):
                    power = np.trapezoid(
                        psd[mask],
                        frequencies[mask]
                    )
                else:
                    power = 0.0

                channel_features.append(
                    np.log10(power + 1e-12)
                )

        all_features.append(channel_features)

    return np.asarray(all_features)


def create_normal_abnormal_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ])


def train_normal_abnormal(
    X,
    y,
    sampling_frequency,
    test_size=0.2,
    random_state=42
):
    """
    Train and evaluate a normal/abnormal EEG classifier.

    X: (epochs, channels, samples)
    y: 0 = normal, 1 = abnormal
    """

    y = np.asarray(y)

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Training requires both normal and abnormal classes."
        )

    features = extract_eeg_features(
        X,
        sampling_frequency
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    model = create_normal_abnormal_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "macro_f1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    }

    print("\nNormal vs Abnormal EEG Results")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(
        f"Balanced Accuracy: "
        f"{results['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1: {results['macro_f1']:.4f}")
    print("Confusion Matrix:")
    print(results["confusion_matrix"])
    print(results["classification_report"])

    return model, results


def save_clinical_model(model, path):
    joblib.dump(model, path)
    print(f"Clinical model saved to: {path}")


def load_clinical_model(path):
    return joblib.load(path)


def predict_normal_abnormal(
    model,
    X,
    sampling_frequency
):
    features = extract_eeg_features(
        X,
        sampling_frequency
    )

    return model.predict(features)
