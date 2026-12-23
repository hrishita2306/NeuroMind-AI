
import mne
from pathlib import Path
from collections import Counter

file_path = Path(
    "datasets/resting/Resting_EEG/sub-001/eeg/"
    "sub-001_task-resting_eeg.set"
)

raw = mne.io.read_raw_eeglab(
    file_path,
    preload=False,
    verbose=False
)

print("\n===== ANNOTATION ANALYSIS =====")

counts = Counter(raw.annotations.description)

for label, count in counts.items():
    print(f"{label}: {count}")

print("\n===== FIRST 20 ANNOTATIONS =====")

for i in range(min(20, len(raw.annotations))):
    print(
        raw.annotations.description[i],
        "at",
        round(raw.annotations.onset[i], 3),
        "seconds"
    )
