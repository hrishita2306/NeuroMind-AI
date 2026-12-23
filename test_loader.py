
from ml.data_loader import load_eeg, display_eeg_metadata

# Replace this with an actual EEG file path
EEG_FILE = "datasets/mindfulness/sample.cnt"

try:
    raw = load_eeg(EEG_FILE)
    metadata = display_eeg_metadata(raw)

except Exception as error:
    print("Error:", error)
