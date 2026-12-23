
import numpy as np
import mne
import pandas as pd

from scipy.signal import welch
from scipy.stats import skew, kurtosis
from scipy.integrate import trapezoid
from scipy.signal import butter


FREQUENCY_BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40),
}


def extract_eeg_features(edf_path):

    # 1. Load EDF recording
    raw = mne.io.read_raw_edf(
        edf_path,
        preload=True,
        verbose="ERROR"
    )

    # 2. Keep EEG channels and exclude bad channels
    raw.pick(picks="eeg", exclude="bads")

    if len(raw.ch_names) == 0:
        raise ValueError("No EEG channels found in this EDF file.")

    original_sfreq = raw.info["sfreq"]

    if original_sfreq <= 80:
        raise ValueError(
            f"Sampling frequency {original_sfreq} Hz is too low."
        )

    # 3. Butterworth bandpass filter: 1–40 Hz, order 4
    raw.filter(
        l_freq=1.0,
        h_freq=40.0,
        method="iir",
        iir_params={
            "order": 4,
            "ftype": "butter"
        },
        verbose="ERROR"
    )

    # 4. Resample to 128 Hz
    raw.resample(128, verbose="ERROR")

    data = raw.get_data()
    sfreq = 128

    channel_count, n_samples = data.shape
    duration_seconds = n_samples / sfreq

    if duration_seconds < 5:
        raise ValueError("EEG recording must be at least 5 seconds.")

    # 5. Welch Power Spectral Density
    frequencies, psd = welch(
        data,
        fs=sfreq,
        nperseg=512,
        axis=1
    )

    # 6. Total power between 1 and 40 Hz
    total_mask = (
        (frequencies >= 1) &
        (frequencies <= 40)
    )

    total_power = trapezoid(
        psd[:, total_mask],
        frequencies[total_mask],
        axis=1
    ) + 1e-12

    features = {}

    # 7. Frequency-domain features
    for band_name, (low, high) in FREQUENCY_BANDS.items():

        band_mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        band_power = trapezoid(
            psd[:, band_mask],
            frequencies[band_mask],
            axis=1
        )

        relative_power = band_power / total_power

        features[f"{band_name}_relative_mean"] = float(
            np.mean(relative_power)
        )

        features[f"{band_name}_relative_std"] = float(
            np.std(relative_power)
        )

        features[f"{band_name}_log_power_mean"] = float(
            np.mean(np.log10(band_power + 1e-12))
        )

    # 8. Time-domain features
    channel_std = np.std(data, axis=1)

    features["signal_std_mean"] = float(
        np.mean(channel_std)
    )

    features["signal_std_std"] = float(
        np.std(channel_std)
    )

    channel_line_length = np.mean(
        np.abs(np.diff(data, axis=1)),
        axis=1
    )

    features["line_length_mean"] = float(
        np.mean(channel_line_length)
    )

    features["mean_absolute_amplitude"] = float(
        np.mean(np.abs(data))
    )

    features["skewness_mean"] = float(
        np.nanmean(skew(data, axis=1))
    )

    features["kurtosis_mean"] = float(
        np.nanmean(kurtosis(data, axis=1))
    )

    features["channel_count"] = int(channel_count)

    features["duration_seconds"] = float(
        duration_seconds
    )

    return features


def extract_feature_dataframe(edf_path, model_artifact):

    features = extract_eeg_features(edf_path)

    feature_columns = model_artifact["feature_columns"]

    missing = [
        column for column in feature_columns
        if column not in features
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    # Preserve the exact feature order used during training
    feature_df = pd.DataFrame(
        [[features[column] for column in feature_columns]],
        columns=feature_columns
    )

    return feature_df
