# TNR incident prediction

Streamlit demonstration of the saved TNR Random Forest pipeline from 7DATA001W Machine Learning in Practice. The app includes single-record prediction, CSV batches, downloadable predictions, session monitoring and a model card.

## Run locally

Use Python 3.14, matching the trained environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Free deployment

1. Upload this folder's contents to the `tnr-incident-prediction` GitHub repository. Keep `models/incident_model.joblib` at its supplied path.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
3. Create an app, select the repository, its branch, and `streamlit_app.py`.
4. Select Python **3.14** under Advanced settings, then deploy.

The source CSV and notebook are not required for inference. No credentials or separate API server are required. The model is loaded once per process; the app does not retrain it.

## Interpretation

The decision threshold is fixed at the development OOF F2 optimum (approximately 0.1125). On 20,000 held-out records, recall was 82.3%, precision 22.8%, and average precision 0.393. These are historical test results, not guaranteed future performance. Alerts require human review. Pre-incident feature availability and weather units require confirmation from original documentation.

The provided input CSV is synthetic. Batch uploads must contain all listed feature columns; extra columns, including target labels, are ignored. Invalid values produce a validation message. Out-of-range temperature readings are handled by the saved preprocessing rules.

## Monitoring and privacy

Monitoring covers the current user's latest 50 requests only, with aggregate input histograms, missingness, unseen categories, latency and alert rate. Session state is temporary and may reset. Download the monitoring summary when evidence must be retained. Persistent production monitoring would require a separate storage service and verified outcome labels.

Only the fitted model, inference source and aggregate development baselines are packaged. No raw training dataset is included. The repository contains a trusted joblib model; do not replace it with an untrusted pickle/joblib file.

## Files

- `streamlit_app.py`: interface
- `prediction.py`: validation, predictions and monitoring calculations
- `tnr_features.py`: importable custom transformer used by the saved pipeline
- `models/incident_model.joblib`: fitted pipeline
- `model_settings.json`: threshold, input schema, category vocabulary and held-out metrics
- `monitor_baseline.json`: aggregate development baselines
- `example_input.csv`: synthetic input template

AI assistance was used to prepare the interface, inference code and tests. Review and acknowledge assistance according to coursework requirements.
