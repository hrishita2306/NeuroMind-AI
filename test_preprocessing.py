
from ml.data_loader import load_eeg
from ml.preprocessing import (
    preprocess_eeg,
    extract_fixed_epochs,
    get_signal_information
)

EEG_FILE = "datasets/mindfulness/sample.cnt"

try:
    raw = load_eeg(EEG_FILE)

    processed = preprocess_eeg(
        raw,
        l_freq=0.1,
        h_freq=40.0,
        notch_freq=50.0,
        average_reference=True
    )

    print("\nPREPROCESSED EEG:")
    print(get_signal_information(processed))

    epochs = extract_fixed_epochs(
        processed,
        duration=5.0
    )

    print("\nEPOCH INFORMATION:")
    print("Number of epochs:", len(epochs))
    print("Epoch shape:", epochs.get_data().shape)

except Exception as error:
    print("Preprocessing error:", error)
