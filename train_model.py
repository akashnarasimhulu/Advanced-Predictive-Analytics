import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib


DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "kc_house_data.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data(path: str = None):
    path = path or DATA_PATH
    df = pd.read_csv(path)
    return df


def _feature_target(df: pd.DataFrame):
    target = "price"
    # select a sensible set of numeric predictors present in the kc_house_data.csv
    features = [
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated",
        "lat",
        "long",
        "sqft_living15",
        "sqft_lot15",
        "grade",
    ]
    X = df[features].copy()
    y = df[target].copy()
    return X, y


def train(save: bool = True, random_state: int = 42):
    df = load_data()
    X, y = _feature_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    numeric_features = X.columns.tolist()
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
        ]
    )

    model = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", model),
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    metrics = {
        "r2": float(r2_score(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
    }

    # feature importances
    try:
        importances = pipeline.named_steps["regressor"].feature_importances_
        feature_names = X.columns.tolist()
        feat_imp = dict(zip(feature_names, importances.tolist()))
    except Exception:
        feat_imp = {}

    if save:
        model_path = os.path.join(MODELS_DIR, "house_price_pipeline.joblib")
        joblib.dump({
            "pipeline": pipeline,
            "metrics": metrics,
            "feature_importances": feat_imp,
            "feature_names": X.columns.tolist(),
        }, model_path)
    else:
        model_path = None

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "model_path": model_path,
        "X_test": X_test,
        "y_test": y_test,
        "preds": preds,
        "feature_importances": feat_imp,
    }


def load_model(path: str = None):
    path = path or os.path.join(MODELS_DIR, "house_price_pipeline.joblib")
    return joblib.load(path)


if __name__ == "__main__":
    print("Training model. This may take a minute...")
    out = train(save=True)
    print("Trained and saved to:", out["model_path"])
    print("Metrics:", out["metrics"])
