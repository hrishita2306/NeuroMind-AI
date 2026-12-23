
import numpy as np
from scipy.signal import butter, sosfiltfilt


DEFAULT_BANDS = [
    (4, 8),    # Theta
    (8, 12),   # Alpha
    (12, 16),
    (16, 20),
    (20, 28),
    (28, 40)
]


def prepare_filter_bank(
    X,
    sampling_frequency,
    bands=DEFAULT_BANDS,
    order=4
):
    """
    Filter EEG epochs into multiple frequency bands.

    Parameters
    ----------
    X : numpy array
        Shape: (epochs, channels, samples)

    sampling_frequency : float
        EEG sampling frequency in Hz.

    Returns
    -------
    list of numpy arrays
        One filtered array per frequency band.
    """

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 3:
        raise ValueError(
            "X must have shape (epochs, channels, samples)."
        )

    nyquist = sampling_frequency / 2
    filtered_bands = []

    for low, high in bands:

        if low <= 0 or high >= nyquist or low >= high:
            raise ValueError(
                f"Invalid band ({low}, {high}) for "
                f"sampling frequency {sampling_frequency} Hz."
            )

        sos = butter(
            order,
            [low, high],
            btype="bandpass",
            fs=sampling_frequency,
            output="sos"
        )

        filtered = sosfiltfilt(
            sos,
            X,
            axis=-1
        )

        filtered_bands.append(filtered)

    return filtered_bands
