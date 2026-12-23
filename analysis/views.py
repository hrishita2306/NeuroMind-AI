
import os
import io
import csv
import base64
import tempfile
from pathlib import Path

import numpy as np
import mne
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import welch
from scipy.integrate import trapezoid

from django.shortcuts import render
from django.conf import settings

from ml.neurological.feature_extractor import (
    extract_feature_dataframe
)


# ==================================================
# SHARED EEG HELPERS
# ==================================================

SUPPORTED_EEG_FORMATS = [
    ".edf", ".bdf", ".gdf",
    ".fif", ".set", ".vhdr", ".cnt"
]


def load_eeg_file(file_path):

    extension = Path(file_path).suffix.lower()

    readers = {
        ".edf": mne.io.read_raw_edf,
        ".bdf": mne.io.read_raw_bdf,
        ".gdf": mne.io.read_raw_gdf,
        ".fif": mne.io.read_raw_fif,
        ".set": mne.io.read_raw_eeglab,
        ".vhdr": mne.io.read_raw_brainvision,
        ".cnt": mne.io.read_raw_cnt,
    }

    if extension not in readers:
        raise ValueError("Unsupported EEG file format.")

    return readers[extension](
        file_path,
        preload=True,
        verbose="ERROR"
    )


def prepare_eeg_recording(raw):

    raw.pick("eeg")
    raw.load_data()

    if len(raw.ch_names) == 0:
        raise ValueError(
            "No EEG channels were found in this recording."
        )

    sfreq = raw.info["sfreq"]

    high_cutoff = min(40.0, sfreq / 2 - 1)

    if high_cutoff <= 0.5:
        raise ValueError(
            "Sampling rate is too low for frequency analysis."
        )

    raw.filter(
        l_freq=0.5,
        h_freq=high_cutoff,
        verbose="ERROR"
    )

    return raw


def save_uploaded_eeg(uploaded_file, directory):

    safe_filename = Path(uploaded_file.name).name

    file_path = Path(directory) / safe_filename

    with open(file_path, "wb") as destination:

        for chunk in uploaded_file.chunks():
            destination.write(chunk)

    return str(file_path)


# ==================================================
# IMAGE ENCODING
# ==================================================

def figure_to_base64(fig):

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=120,
        bbox_inches="tight"
    )

    buffer.seek(0)

    encoded = base64.b64encode(
        buffer.read()
    ).decode("utf-8")

    plt.close(fig)

    return encoded


# ==================================================
# EEG WAVEFORM GENERATION
# ==================================================

def generate_waveform(raw):

    sfreq = raw.info["sfreq"]

    duration = min(10, raw.times[-1])

    samples = max(1, int(duration * sfreq))

    data = raw.get_data(
        start=0,
        stop=samples
    ) * 1e6

    channels = min(8, data.shape[0])

    fig, ax = plt.subplots(
        channels,
        1,
        figsize=(13, max(4, channels * 1.5)),
        sharex=True
    )

    if channels == 1:
        ax = [ax]

    times = np.arange(samples) / sfreq

    for i in range(channels):

        ax[i].plot(
            times,
            data[i],
            linewidth=0.65
        )

        ax[i].set_ylabel(
            raw.ch_names[i],
            fontsize=8
        )

        ax[i].grid(alpha=0.2)

    ax[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        "EEG Waveform - First 10 Seconds",
        fontsize=14
    )

    fig.tight_layout()

    return figure_to_base64(fig)


# ==================================================
# FREQUENCY BAND ANALYSIS
# ==================================================

def generate_frequency_analysis(raw):

    sfreq = raw.info["sfreq"]

    data = raw.get_data() * 1e6

    nperseg = min(
        int(4 * sfreq),
        data.shape[1]
    )

    if nperseg < 8:
        raise ValueError(
            "Recording is too short for frequency analysis."
        )

    frequencies, psd = welch(
        data,
        fs=sfreq,
        nperseg=nperseg,
        axis=1
    )

    mean_psd = np.mean(psd, axis=0)

    bands = {
        "Delta": (0.5, 4),
        "Theta": (4, 8),
        "Alpha": (8, 13),
        "Beta": (13, 30),
        "Gamma": (30, min(40, sfreq / 2)),
    }

    results = []

    for name, (low, high) in bands.items():

        mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        if np.sum(mask) < 2 or high <= low:
            power = 0.0

        else:
            power = trapezoid(
                mean_psd[mask],
                frequencies[mask]
            )

        results.append({
            "name": name,
            "power": float(power)
        })

    total_power = sum(
        item["power"] for item in results
    )

    for item in results:

        if total_power > 0:

            item["relative"] = (
                item["power"] / total_power * 100
            )

        else:
            item["relative"] = 0.0

        item["power"] = round(item["power"], 4)
        item["relative"] = round(item["relative"], 4)

    fig, ax = plt.subplots(figsize=(10, 5))

    names = [item["name"] for item in results]
    powers = [item["power"] for item in results]

    ax.bar(names, powers)

    ax.set_title("EEG Frequency Band Power")
    ax.set_xlabel("Frequency Band")
    ax.set_ylabel("Power (µV²)")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    frequency_plot = figure_to_base64(fig)

    return results, frequency_plot


# ==================================================
# PRE / POST COMPARISON HELPER
# ==================================================

def compare_frequency_results(pre_results, post_results):

    comparison = []

    for pre, post in zip(pre_results, post_results):

        pre_value = pre["relative"]
        post_value = post["relative"]

        difference = post_value - pre_value

        if pre_value != 0:
            percentage_change = (
                difference / pre_value
            ) * 100
        else:
            percentage_change = 0.0

        comparison.append({

            "name": pre["name"],

            "pre": round(pre_value, 2),

            "post": round(post_value, 2),

            "difference": round(difference, 2),

            "percentage_change": round(
                percentage_change, 2
            ),

        })

    return comparison


# ==================================================
# BRAIN-WAVE EXPLANATIONS
# ==================================================

BAND_EXPLANATIONS = [

    {
        "name": "Delta",
        "range": "0.5–4 Hz",
        "meaning": (
            "Associated with slow-wave activity and deep sleep. "
            "Delta activity is also observed in other brain states."
        ),
        "daily_life": (
            "Related to restorative sleep and slow-wave brain activity."
        ),
    },

    {
        "name": "Theta",
        "range": "4–8 Hz",
        "meaning": (
            "Associated with memory processes, internal attention "
            "and aspects of cognitive control."
        ),
        "daily_life": (
            "Can be relevant to memory, learning and internally "
            "focused attention."
        ),
    },

    {
        "name": "Alpha",
        "range": "8–13 Hz",
        "meaning": (
            "Commonly associated with relaxed wakefulness and "
            "regulation of attention."
        ),
        "daily_life": (
            "Often studied during relaxed wakefulness and "
            "intentional attention regulation."
        ),
    },

    {
        "name": "Beta",
        "range": "13–30 Hz",
        "meaning": (
            "Associated with alertness, active thinking and "
            "sensorimotor processing."
        ),
        "daily_life": (
            "Relevant to active thinking, concentration and "
            "preparation for movement."
        ),
    },

    {
        "name": "Gamma",
        "range": "30–40 Hz",
        "meaning": (
            "Associated with higher-frequency neural activity "
            "and information integration."
        ),
        "daily_life": (
            "Studied in relation to complex information processing "
            "and coordination of neural activity."
        ),
    },

]


# ==================================================
# DASHBOARD
# ==================================================

def dashboard(request):

    context = {
        "project_name": "NeuroMind AI",
        "project_subtitle": "EEG-Based Mindfulness & Neurological Analysis",
        "mindfulness_status": "MBSR analysis integrated",
        "neurological_status": "Model integrated",
        "models_trained": 1,
        "total_algorithms": 4,
    }

    return render(
        request,
        "analysis/dashboard.html",
        context
    )


# ==================================================
# EEG ANALYSIS PAGE
# ==================================================

def eeg_analysis(request):

    context = {}

    if request.method == "POST":

        uploaded_file = request.FILES.get("eeg_file")

        if not uploaded_file:

            context["error_message"] = (
                "Please select an EEG file."
            )

            return render(
                request,
                "analysis/eeg_analysis.html",
                context
            )

        extension = Path(uploaded_file.name).suffix.lower()

        if extension not in SUPPORTED_EEG_FORMATS:

            context["error_message"] = (
                "Unsupported EEG file format."
            )

            return render(
                request,
                "analysis/eeg_analysis.html",
                context
            )

        try:

            with tempfile.TemporaryDirectory() as temp_dir:

                file_path = save_uploaded_eeg(
                    uploaded_file,
                    temp_dir
                )

                raw = load_eeg_file(file_path)

                raw = prepare_eeg_recording(raw)

                waveform = generate_waveform(raw)

                frequency_results, frequency_plot = (
                    generate_frequency_analysis(raw)
                )

                sfreq = raw.info["sfreq"]

                duration = raw.n_times / sfreq

                context["analysis_result"] = {

                    "filename": uploaded_file.name,

                    "channels": len(raw.ch_names),

                    "sampling_rate": round(sfreq, 2),

                    "duration": round(duration, 2),

                    "waveform": waveform,

                    "frequency_plot": frequency_plot,

                    "frequency_results": frequency_results,

                }

        except Exception as error:

            context["error_message"] = (
                "EEG processing failed: " + str(error)
            )

    return render(
        request,
        "analysis/eeg_analysis.html",
        context
    )


# ==================================================
# MINDFULNESS CSV LOADING
# ==================================================

def load_mindfulness_csv(path):

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def normalize_summary_rows(rows):

    normalized = []

    for row in rows:

        participant = (
            row.get("participant")
            or row.get("participant_id")
            or ""
        )

        session = row.get("session", "")

        group = (
            row.get("intervention_group")
            or row.get("group")
            or ""
        )

        normalized.append({

            "participant": participant,

            "session": session,

            "intervention_group": group,

            "delta_relative": row.get("delta_relative", ""),

            "theta_relative": row.get("theta_relative", ""),

            "alpha_relative": row.get("alpha_relative", ""),

            "beta_relative": row.get("beta_relative", ""),

            "gamma_relative": row.get("gamma_relative", ""),

        })

    return normalized


def normalize_change_rows(rows):

    normalized = []

    for row in rows:

        normalized.append({

            "participant": (
                row.get("participant")
                or row.get("participant_id")
                or ""
            ),

            "intervention_group": (
                row.get("intervention_group")
                or row.get("group")
                or ""
            ),

            "delta_change": row.get("delta_change", ""),

            "theta_change": row.get("theta_change", ""),

            "alpha_change": row.get("alpha_change", ""),

            "beta_change": row.get("beta_change", ""),

            "gamma_change": row.get("gamma_change", ""),

        })

    return normalized


# ==================================================
# BUILD PARTICIPANT PRE / POST COMPARISON
# ==================================================

def build_participant_comparisons(summary_rows):

    participants = {}

    bands = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "gamma"
    ]

    for row in summary_rows:

        participant = row["participant"]

        if participant not in participants:

            participants[participant] = {

                "participant": participant,

                "group": row["intervention_group"],

                "pre": None,

                "post": None,

            }

        session = str(row["session"]).lower()

        if "01" in session:

            participants[participant]["pre"] = row

        elif "02" in session:

            participants[participant]["post"] = row

    comparison_rows = []

    for participant_data in participants.values():

        pre = participant_data["pre"]
        post = participant_data["post"]

        if not pre or not post:
            continue

        item = {

            "participant": participant_data["participant"],

            "group": participant_data["group"],

            "pre_label": "Session 01",

            "post_label": "Session 02",

        }

        for band in bands:

            pre_value = float(
                pre.get(band + "_relative") or 0
            )

            post_value = float(
                post.get(band + "_relative") or 0
            )

            item["pre_" + band] = round(
                pre_value * 100, 2
            ) if pre_value <= 1 else round(pre_value, 2)

            item["post_" + band] = round(
                post_value * 100, 2
            ) if post_value <= 1 else round(post_value, 2)

            item[band + "_difference"] = round(
                (post_value - pre_value) * 100
                if pre_value <= 1 and post_value <= 1
                else post_value - pre_value,
                2
            )

        comparison_rows.append(item)

    return comparison_rows


# ==================================================
# GROUP CHANGE INTERPRETATION
# ==================================================

def build_group_change_summary(comparison_rows):

    groups = {}

    bands = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "gamma"
    ]

    for row in comparison_rows:

        group = row["group"]

        if group not in groups:

            groups[group] = {
                band: [] for band in bands
            }

        for band in bands:

            groups[group][band].append(
                row[band + "_difference"]
            )

    summaries = []

    for group, values in groups.items():

        item = {
            "group": group,
            "changes": []
        }

        for band in bands:

            numbers = values[band]

            average = (
                sum(numbers) / len(numbers)
                if numbers else 0
            )

            item["changes"].append({

                "band": band.capitalize(),

                "average_change": round(average, 2),

                "direction": (
                    "Increase" if average > 0
                    else "Decrease" if average < 0
                    else "No average change"
                ),

            })

        summaries.append(item)

    return summaries


# ==================================================
# MBSR UPLOAD COMPARISON
# ==================================================

def process_mindfulness_uploads(pre_file, post_file):

    allowed = SUPPORTED_EEG_FORMATS

    for uploaded in [pre_file, post_file]:

        extension = Path(uploaded.name).suffix.lower()

        if extension not in allowed:

            raise ValueError(
                "Please upload supported EEG files such as EDF, BDF, GDF or SET."
            )

    with tempfile.TemporaryDirectory() as temp_dir:

        pre_path = save_uploaded_eeg(
            pre_file,
            Path(temp_dir) / "pre"
        ) if False else None

        # Create separate directories for the two recordings.
        pre_dir = Path(temp_dir) / "pre"
        post_dir = Path(temp_dir) / "post"

        pre_dir.mkdir()
        post_dir.mkdir()

        pre_path = save_uploaded_eeg(
            pre_file,
            pre_dir
        )

        post_path = save_uploaded_eeg(
            post_file,
            post_dir
        )

        pre_raw = load_eeg_file(pre_path)
        post_raw = load_eeg_file(post_path)

        pre_raw = prepare_eeg_recording(pre_raw)
        post_raw = prepare_eeg_recording(post_raw)

        pre_results, pre_plot = generate_frequency_analysis(
            pre_raw
        )

        post_results, post_plot = generate_frequency_analysis(
            post_raw
        )

        comparison = compare_frequency_results(
            pre_results,
            post_results
        )

        return {

            "pre_filename": pre_file.name,

            "post_filename": post_file.name,

            "pre_channels": len(pre_raw.ch_names),

            "post_channels": len(post_raw.ch_names),

            "pre_sampling_rate": round(
                pre_raw.info["sfreq"], 2
            ),

            "post_sampling_rate": round(
                post_raw.info["sfreq"], 2
            ),

            "pre_plot": pre_plot,

            "post_plot": post_plot,

            "comparison": comparison,

        }


# ==================================================
# MINDFULNESS STUDY PAGE
# ==================================================

def mindfulness_analysis(request):

    results_dir = (
        Path(settings.BASE_DIR)
        / "results"
        / "stieger"
        / "stieger_mbsr_results"
    )

    context = {

        "algorithms": [
            "CSP + SVM",
            "FBCSP + SVM",
            "Shallow ConvNet",
            "Deep ConvNet",
        ],

        "algorithm_results": [

            {
                "name": "CSP + SVM",
                "accuracy": 32.90,
                "f1": 32.43,
            },

            {
                "name": "FBCSP + SVM",
                "accuracy": 31.78,
                "f1": 27.75,
            },

            {
                "name": "Shallow ConvNet",
                "accuracy": 46.13,
                "f1": 45.94,
            },

            {
                "name": "Deep ConvNet",
                "accuracy": 35.58,
                "f1": 29.21,
            },

        ],

        "total_epochs": 3590,

        "participants": 4,

        "channels": 62,

        "sampling_rate": 250,

        "sessions": 2,

        "dataset_name": "Stieger et al. (2021)",

        "summary_rows": [],

        "change_rows": [],

        "comparison_rows": [],

        "group_change_summaries": [],

        "band_explanations": BAND_EXPLANATIONS,

        "group_chart": None,

        "individual_chart": None,

        "analysis_loaded": False,

        "upload_comparison": None,

    }

    # ----------------------------------------------
    # LOAD EXISTING DATASET ANALYSIS
    # ----------------------------------------------

    try:

        summary_path = (
            results_dir
            / "stieger_participant_session_summary.csv"
        )

        changes_path = (
            results_dir
            / "stieger_participant_session_changes.csv"
        )

        group_image = (
            results_dir
            / "stieger_group_frequency_comparison.png"
        )

        individual_image = (
            results_dir
            / "stieger_individual_session_changes.png"
        )

        summary_data = load_mindfulness_csv(
            summary_path
        )

        change_data = load_mindfulness_csv(
            changes_path
        )

        context["summary_rows"] = normalize_summary_rows(
            summary_data
        )

        context["change_rows"] = normalize_change_rows(
            change_data
        )

        context["comparison_rows"] = (
            build_participant_comparisons(
                context["summary_rows"]
            )
        )

        context["group_change_summaries"] = (
            build_group_change_summary(
                context["comparison_rows"]
            )
        )

        with open(group_image, "rb") as file:

            context["group_chart"] = base64.b64encode(
                file.read()
            ).decode("utf-8")

        with open(individual_image, "rb") as file:

            context["individual_chart"] = base64.b64encode(
                file.read()
            ).decode("utf-8")

        context["analysis_loaded"] = True

    except Exception as error:

        context["analysis_loaded"] = False

        context["data_error"] = str(error)

    # ----------------------------------------------
    # PROCESS TWO UPLOADED EEG RECORDINGS
    # ----------------------------------------------

    if request.method == "POST":

        pre_file = request.FILES.get("pre_eeg_file")

        post_file = request.FILES.get("post_eeg_file")

        if not pre_file or not post_file:

            context["upload_error"] = (
                "Please upload both the pre-intervention "
                "and post-intervention EEG recordings."
            )

        else:

            try:

                context["upload_comparison"] = (
                    process_mindfulness_uploads(
                        pre_file,
                        post_file
                    )
                )

            except Exception as error:

                context["upload_error"] = (
                    "MBSR comparison failed: " + str(error)
                )

    return render(
        request,
        "analysis/mindfulness.html",
        context
    )


# ==================================================
# NEUROLOGICAL SCREENING
# ==================================================

def neurological_screening(request):

    context = {}

    if request.method == "POST":

        uploaded_file = request.FILES.get("eeg_file")

        if not uploaded_file:

            context["error_message"] = (
                "Please select an EDF file."
            )

            return render(
                request,
                "analysis/neurological.html",
                context
            )

        if Path(uploaded_file.name).suffix.lower() != ".edf":

            context["error_message"] = (
                "Please upload an EDF (.edf) EEG recording."
            )

            return render(
                request,
                "analysis/neurological.html",
                context
            )

        try:

            model_path = (
                Path(settings.BASE_DIR)
                / "models"
                / "neurological"
                / "nmt_best_pilot_model.joblib"
            )

            if not model_path.exists():

                raise FileNotFoundError(
                    "Trained neurological model was not found."
                )

            artifact = joblib.load(model_path)

            model = artifact["model"]

            if "classes" not in artifact:
                raise ValueError(
                    "Model artifact does not contain class labels."
                )

            if "feature_columns" not in artifact:
                raise ValueError(
                    "Model artifact does not contain feature columns."
                )

            class_mapping = {
                int(index): str(label).lower()
                for index, label in enumerate(artifact["classes"])
            }

            with tempfile.TemporaryDirectory() as temp_dir:

                safe_filename = Path(
                    uploaded_file.name
                ).name

                file_path = (
                    Path(temp_dir) / safe_filename
                )

                with open(file_path, "wb") as destination:

                    for chunk in uploaded_file.chunks():
                        destination.write(chunk)

                feature_df = extract_feature_dataframe(
                    str(file_path),
                    artifact
                )

                feature_values = feature_df.to_numpy(
                    dtype=float
                )

                if not np.isfinite(feature_values).all():

                    raise ValueError(
                        "EEG feature extraction produced invalid values."
                    )

                if len(feature_df.columns) != len(
                    artifact["feature_columns"]
                ):

                    raise ValueError(
                        "Extracted feature count does not match model requirements."
                    )

                prediction = model.predict(
                    feature_df
                )[0]

                probabilities = model.predict_proba(
                    feature_df
                )[0]

                predicted_label = class_mapping.get(
                    int(prediction)
                )

                if predicted_label not in ("normal", "abnormal"):

                    raise ValueError(
                        f"Unexpected model prediction: {prediction}"
                    )

                probability_map = {

                    class_mapping[int(label)]: float(probability)

                    for label, probability in zip(
                        model.classes_,
                        probabilities
                    )

                }

                display_label = (
                    "Normal"
                    if predicted_label == "normal"
                    else "Abnormal"
                )

                context["prediction_result"] = {

                    "filename": uploaded_file.name,

                    "label": display_label,

                    "confidence": round(
                        probability_map[predicted_label] * 100,
                        2
                    ),

                    "normal_probability": round(
                        probability_map.get("normal", 0) * 100,
                        2
                    ),

                    "abnormal_probability": round(
                        probability_map.get("abnormal", 0) * 100,
                        2
                    ),

                    "model_name": artifact["model_name"],

                    "feature_count": len(
                        artifact["feature_columns"]
                    ),

                }

        except Exception as error:

            context["error_message"] = (
                "Neurological screening failed: " + str(error)
            )

    return render(
        request,
        "analysis/neurological.html",
        context
    )


# ==================================================
# RESTING EEG RESULTS
# ==================================================

def resting_results(request):

    context = {

        "participant": "sub-059",

        "total_recordings": 34,

        "channels": 128,

        "sampling_rate": 250,

        "duration": "604.4 seconds",

        "frequency_results": [

            {
                "name": "Delta",
                "power": "296.6010",
                "relative": "71.3125"
            },

            {
                "name": "Theta",
                "power": "28.8809",
                "relative": "6.9439"
            },

            {
                "name": "Alpha",
                "power": "74.1762",
                "relative": "17.8344"
            },

            {
                "name": "Beta",
                "power": "14.0685",
                "relative": "3.3825"
            },

            {
                "name": "Gamma",
                "power": "2.1904",
                "relative": "0.5267"
            },

        ],

    }

    return render(
        request,
        "analysis/resting_results.html",
        context
    )
