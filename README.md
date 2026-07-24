# House Price Model UI

This project provides a simple training module and a Streamlit UI to train a house-price regression model (based on the `kc_house_data.csv`) and make quick predictions locally.

Prerequisites
- Python 3.8+
- Git (optional)

Setup
1. Create and activate a virtual environment (Windows example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Ensure the dataset exists at `data/kc_house_data.csv`.

Run the app

```powershell
streamlit run app.py
```

This opens a browser window at `http://localhost:8501` where you can train the model and make predictions.

The web UI also shows interactive diagnostics (actual vs predicted, residuals, feature importances) after training or when a saved model is loaded.

Docker (optional)

Build and run with Docker (useful to virtualize the app across platforms):

```powershell
docker build -t house-price-app .
docker run -p 8501:8501 house-price-app
```

Or with docker-compose:

```powershell
docker-compose up --build
```

The app will be available at `http://localhost:8501` when running in Docker.

Files added
- `train_model.py`: training and model persistence
- `app.py`: Streamlit UI
- `requirements.txt`: Python deps
- `README.md`: this file

Model
The training script saves the pipeline and metrics to `models/house_price_pipeline.joblib`.

Next steps
- Optionally commit the files and create a small dataset validation before training on full data.
