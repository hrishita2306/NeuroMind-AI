# NeuroMind AI

### An EEG-Based Deep Learning and Machine Learning Framework for Mindfulness Meditation Analysis and Neurological Disease Prediction

## Project Overview

NeuroMind AI is an EEG-based research project that combines Deep Learning and Machine Learning techniques to analyze mindfulness meditation patterns and perform neurological screening.

The project consists of three major modules:

1. **Resting EEG Analysis** – Processes resting-state EEG signals and extracts relevant signal characteristics.
2. **Mindfulness Meditation Analysis** – Analyzes EEG recordings associated with mindfulness meditation using machine learning and deep learning approaches.
3. **Neurological Screening** – Uses EEG-derived features to classify recordings into normal and abnormal categories.

## Technologies Used

- Python
- Django
- HTML, CSS, JavaScript
- NumPy and Pandas
- Scikit-learn
- PyTorch
- MNE
- Matplotlib

## Machine Learning Models

The project implements the following approaches:

- Shallow ConvNet
- Deep ConvNet
- CSP + SVM
- FBCSP + SVM
- Random Forest for neurological screening

## Project Structure

```text
NeuroMind-AI/
├── manage.py
├── README.md
├── requirements.txt
├── config/
├── analysis/
├── ml/
├── models/
└── results/
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd NeuroMind-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Apply migrations

```bash
python manage.py migrate
```

### 6. Run the application

```bash
python manage.py runserver
```

Open:

```text
http://127.0.0.1:8000/
```

## Research and Dataset

The project uses EEG datasets for mindfulness meditation analysis and neurological screening. Dataset files and their corresponding processing requirements should be prepared separately where necessary.

## Project Purpose

The objective is to explore EEG signal processing, mindfulness-related brain activity analysis, deep learning, and machine learning-based neurological screening within a unified application.

## Disclaimer

This is an academic research project and is not intended to replace professional medical diagnosis.
