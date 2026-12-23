
from pathlib import Path
import mne


SUPPORTED_FORMATS = {
    ".edf": "edf",
    ".bdf": "bdf",
    ".gdf": "gdf",
    ".fif": "fif",
    ".set": "eeglab",
    ".vhdr": "brainvision",
    ".cnt": "cnt",
}


def load_eeg(file_path):
    """
    Load raw EEG recordings using MNE.

    Supported formats:
    EDF, BDF, GDF, FIF, EEGLAB SET,
    BrainVision VHDR and Neuroscan CNT.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"EEG file not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported EEG format: {extension}"
        )

    file_type = SUPPORTED_FORMATS[extension]

    readers = {
        "edf": mne.io.read_raw_edf,
        "bdf": mne.io.read_raw_bdf,
        "gdf": mne.io.read_raw_gdf,
        "fif": mne.io.read_raw_fif,
        "eeglab": mne.io.read_raw_eeglab,
        "brainvision": mne.io.read_raw_brainvision,
        "cnt": mne.io.read_raw_cnt,
    }

    try:
        raw = readers[file_type](
            str(file_path),
            preload=True,
            verbose="ERROR"
        )

        print("EEG loaded successfully!")

        return raw

    except Exception as error:
        raise RuntimeError(
            f"Could not load EEG recording: {error}"
        )


def get_eeg_metadata(raw):
    """
    Extract basic information from an EEG recording.
    """

    metadata = {
        "sampling_frequency": raw.info["sfreq"],
        "number_of_channels": len(raw.ch_names),
        "channel_names": raw.ch_names,
        "duration_seconds": raw.n_times / raw.info["sfreq"],
        "number_of_samples": raw.n_times,
        "recording_duration_minutes": (
            raw.n_times / raw.info["sfreq"]
        ) / 60
    }

    return metadata


def display_eeg_metadata(raw):

    metadata = get_eeg_metadata(raw)

    print("\n========== EEG INFORMATION ==========")

    for key, value in metadata.items():
        print(f"{key}: {value}")

    print("=====================================\n")

    return metadata
