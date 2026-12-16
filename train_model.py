import os

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from model_features import FEATURE_NAMES


def main():
    dataset = fetch_california_housing()
    if tuple(dataset.feature_names) != FEATURE_NAMES:
        raise ValueError("Dataset features do not match the API feature schema.")

    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
    )

    model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.1,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    mae_usd = mean_absolute_error(y_test, predictions) * 100_000
    score = r2_score(y_test, predictions)

    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    joblib.dump(
        {
            "model": model,
            "feature_names": list(FEATURE_NAMES),
            "target_scale": 100_000,
        },
        model_path,
    )

    print("Saved trained model to {}".format(model_path))
    print("Test mean absolute error: ${:,.0f}".format(mae_usd))
    print("Test R-squared: {:.3f}".format(score))


if __name__ == "__main__":
    main()
