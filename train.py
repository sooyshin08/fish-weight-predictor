from pathlib import Path
from math import sqrt

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).with_name("Fish.csv")
MODEL_PATH = Path(__file__).with_name("model.joblib")
MINIMUM_R2 = 0.80


def main() -> None:
    data = pd.read_csv(DATA_PATH).dropna()
    data = data.loc[data["Weight"] > 0]

    features = data.drop(columns="Weight")
    target = data["Weight"]
    categorical_features = ["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    models = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300, random_state=42
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    best_name = ""
    best_model = None
    best_r2 = float("-inf")

    for name, regressor in models.items():
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "species",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                )
            ],
            remainder="passthrough",
        )
        model = Pipeline(
            steps=[("preprocessing", preprocessing), ("regressor", regressor)]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = sqrt(mean_squared_error(y_test, predictions))
        print(f"{name}:")
        print(f"  R2:   {r2:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")

        if r2 > best_r2:
            best_name = name
            best_model = model
            best_r2 = r2

    if best_model is None:
        raise RuntimeError("No regression model was trained.")
    if best_r2 < MINIMUM_R2:
        raise RuntimeError(
            f"Best test R2 ({best_r2:.4f}) is below the required {MINIMUM_R2:.2f}."
        )

    joblib.dump(best_model, MODEL_PATH)
    print(f"Best model: {best_name} (R2: {best_r2:.4f})")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()