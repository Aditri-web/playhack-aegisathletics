# AegisAthletics — PlayHack ML Hackathon Submission

This package contains the fully trained stacked ensemble model for predicting athlete injury risk, onset timings, and recovery periods.

## Setup
Ensure you have the required libraries installed:
```bash
pip install -r requirements.txt
```

## Running Inference
To generate a formatted submission file (`submission.csv`) from any test directory containing the standard wearable tables:
```bash
python predict.py <path_to_test_data_directory> [output_file.csv]
```

Example:
```bash
python predict.py ./playhack_data submission_playhack.csv
```
