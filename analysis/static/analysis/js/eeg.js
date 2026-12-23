
const fileInput = document.getElementById("eegFile");
const uploadForm = document.getElementById("uploadForm");

const fileInfo = document.getElementById("fileInfo");
const infoName = document.getElementById("infoName");
const infoFormat = document.getElementById("infoFormat");
const infoSize = document.getElementById("infoSize");
const infoStatus = document.getElementById("infoStatus");
const uploadMessage = document.getElementById("uploadMessage");

const supportedFormats = [
    "edf", "bdf", "gdf", "fif", "set", "vhdr", "cnt"
];

fileInput.addEventListener("change", function () {
    const file = fileInput.files[0];

    if (!file) return;

    const extension = file.name.split(".").pop().toLowerCase();

    if (!supportedFormats.includes(extension)) {
        alert("Unsupported EEG format. Please select EDF, BDF, GDF, FIF, SET, VHDR or CNT.");
        fileInput.value = "";
        return;
    }

    const sizeMB = (file.size / (1024 * 1024)).toFixed(2);

    fileInfo.textContent = `Selected: ${file.name}`;
    infoName.textContent = file.name;
    infoFormat.textContent = extension.toUpperCase();
    infoSize.textContent = `${sizeMB} MB`;
    infoStatus.textContent = "Selected — not inspected";
    infoStatus.style.color = "#e8bf76";

    uploadMessage.textContent =
        "File selected successfully. Server-side EEG inspection is the next step.";
});

uploadForm.addEventListener("submit", function (event) {
    event.preventDefault();

    if (!fileInput.files.length) {
        alert("Please select an EEG file first.");
        return;
    }

    uploadMessage.textContent =
        "File selection is working. Actual EEG inspection has not been connected yet.";
});
