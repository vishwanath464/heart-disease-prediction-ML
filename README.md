# Heart Disease Prediction

A small Streamlit application that uses a trained K-Nearest Neighbors (KNN) classifier to estimate heart disease risk from patient measurements. The repository includes the app, the fitted model and preprocessing artifacts, and the notebook used for the project.

> **For educational use only.** This application is not a medical device and its output is not a diagnosis or a substitute for advice from a qualified healthcare professional.

## Project files

| File | Description |
| --- | --- |
| `app.py` | Streamlit interface and prediction flow |
| `KNN_heart.pkl` | Trained KNN classifier |
| `scaler.pkl` | Fitted feature scaler |
| `columns.pkl` | Expected model input columns |
| `heart ml project.ipynb` | Project notebook |
| `requirements.txt` | Python dependencies |

## Run locally

Use Python 3.9 or newer. From the project directory, create and activate a virtual environment, then install dependencies and start Streamlit:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`, where the app can be opened in a browser.

## How to use

1. Enter the patient's age and clinical measurements, and select the categorical values.
2. Select **Predict**.
3. Read the estimated risk category and model probability shown by the app.

The app applies the saved scaler and sends the input columns in the order expected by the saved model. Keep all three `.pkl` files alongside `app.py`.

## Screenshots

Add screenshots of the running application 
<img width="1920" height="1080" alt="Screenshot (1555)" src="https://github.com/user-attachments/assets/36c59d11-71ca-4fa2-aa55-e0f91c0f0895" />

<img width="1920" height="1080" alt="Screenshot (1556)" src="https://github.com/user-attachments/assets/c929eccf-2073-48b8-aca1-943714f3cdc6" />

<img width="1920" height="1080" alt="Screenshot (1557)" src="https://github.com/user-attachments/assets/bf4d5247-4edf-443b-89d3-c15a5e878384" />


## Notes

- The serialized model files were created with specific Python library versions. If loading a pickle fails, install the versions used to train the artifacts and rerun the app.
- The dataset is not included in this workspace; the notebook is provided for project context.
