# Posture Checker

This is a deep learning project that checks push-up and 
squat form from video, then gives a rating and tips.

## Getting the data

1. Download **Dataset Exercise-wise.zip** (Version 3) from
   https://data.mendeley.com/datasets/kgbb3yn47p/3
2. Put it, unchanged, in `data/raw/`.
3. Run the notebook. It extracts only the push-up and squat videos.

Licence: CC BY 4.0. The full citation is in the notebook's data card.

## Setup (Windows, NVIDIA GPU)

Run these in a terminal opened in the project folder (the one with this README).

1. Create a virtual environment:
   `py -3.12 -m venv .venv`
   (macOS or Linux: `python3 -m venv .venv`)
2. Activate it:
   - PowerShell (VS Code's default): `.venv\Scripts\Activate.ps1`
   - Command Prompt: `.venv\Scripts\activate.bat`
   - macOS or Linux: `source .venv/bin/activate`
3. Install the packages:
   `python -m pip install -r requirements.txt`

For the exact versions used, install from `requirements-lock.txt` instead,
adding `--extra-index-url https://download.pytorch.org/whl/cu132`.