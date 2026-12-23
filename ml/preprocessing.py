
import numpy as np
import mne


def preprocess_eeg(
    raw,
    l_freq=0.1,
    h_freq=40.0,
    notch_freq=50.0,
    average_reference=True,
    resample_freq=None
):
    """
    Preprocess continuous EEG data.

    Parameters:
        raw: MNE Raw object
        l_freq: High-pass cutoff frequency
        h_freq: Low-pass cutoff frequency
        notch_freq: Power-line frequency
        average_reference: Apply average EEG reference
        resample_freq: Optional new sampling frequency

    Returns:
        Preprocessed MNE Raw object
    """

    # Work on a copy to preserve original recording
    processed = raw.copy()

    # Select EEG channels
    eeg_channels = mne.pick_types(
        processed.info,
        eeg=True,
        eog=False,
        ecg=False,
        emg=False,
        exclude=[]
    )

    if len(eeg_channels) == 0:
        raise ValueError("No EEG channels found in recording.")

    processed.pick(eeg_channels)

    # Bandpass filtering
    nyquist = processed.info["sfreq"] / 2

    if l_freq is not None and l_freq <= 0:
        raise ValueError("High-pass frequency must be positive.")

    if h_freq is not None and h_freq >= nyquist:
        raise ValueError(
            f"High-pass limit must be below Nyquist ({nyquist} Hz)."
        )

    processed.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        method="fir",
        phase="zero",
        verbose="ERROR"
    )

    # Notch filtering
    if notch_freq is not None:
        harmonics = np.arange(
            notch_freq,
            nyquist,
            notch_freq
        )

        if len(harmonics) > 0:
            processed.notch_filter(
                freqs=harmonics,
                verbose="ERROR"
            )

    # Average reference
    if average_reference:
        processed.set_eeg_reference(
            ref_channels="average",
            projection=False,
            verbose="ERROR"
        )

    # Optional resampling
    if resample_freq is not None:
        if resample_freq <= 0:
            raise ValueError("Resampling frequency must be positive.")

        processed.resample(
            sfreq=resample_freq,
            verbose="ERROR"
        )

    return processed


def extract_fixed_epochs(
    raw,
    duration=5.0,
    overlap=0.0
):
    """
    Divide continuous EEG into fixed-length epochs.

    Useful when recordings do not contain event markers.
    """

    if duration <= 0:
        raise ValueError("Epoch duration must be positive.")

    if overlap < 0 or overlap >= duration:
        raise ValueError(
            "Overlap must be >= 0 and smaller than duration."
        )

    events = mne.make_fixed_length_events(
        raw,
        duration=duration,
        overlap=overlap
    )

    epochs = mne.Epochs(
        raw,
        events,
        event_id=None,
        tmin=0,
        tmax=duration - 1 / raw.info["sfreq"],
        baseline=None,
        preload=True,
        reject_by_annotation=True,
        verbose="ERROR"
    )

    return epochs


def extract_event_epochs(
    raw,
    event_id,
    tmin=0.0,
    tmax=5.0
):
    """
    Extract epochs using actual event markers or annotations.
    """

    events, event_mapping = mne.events_from_annotations(
        raw,
        verbose="ERROR"
    )

    if not event_id:
        raise ValueError("Please provide an event ID mapping.")

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        reject_by_annotation=True,
        verbose="ERROR"
    )

    return epochs


def get_signal_information(raw):

    data = raw.get_data()

    return {
        "channels": len(raw.ch_names),
        "sampling_frequency": raw.info["sfreq"],
        "duration_seconds": raw.n_times / raw.info["sfreq"],
        "samples": raw.n_times,
        "signal_shape": data.shape,
        "mean_amplitude": float(np.mean(data)),
        "standard_deviation": float(np.std(data))
    }
