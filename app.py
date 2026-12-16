import math
import os
from functools import lru_cache

import joblib
from flask import Flask, jsonify, request

from model_features import FEATURE_NAMES


@lru_cache(maxsize=1)
def load_model(model_path):
    return joblib.load(model_path)


def create_app():
    app = Flask(__name__)
    model_path = os.environ.get(
        "MODEL_PATH",
        os.path.join(os.path.dirname(__file__), "model.joblib"),
    )

    @app.get("/")
    def index():
        return jsonify(
            {
                "status": "ok",
                "message": "California housing prediction API is running.",
                "predict_endpoint": "POST /predict",
                "features": list(FEATURE_NAMES),
            }
        )

    @app.post("/predict")
    def predict():
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json."}), 400

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "The JSON body must be an object."}), 400

        features = payload.get("features")
        if not isinstance(features, dict):
            return jsonify(
                {"error": "'features' must be an object of named housing values."}
            ), 400

        missing = [name for name in FEATURE_NAMES if name not in features]
        extra = [name for name in features if name not in FEATURE_NAMES]
        if missing or extra:
            return jsonify(
                {
                    "error": "Provide exactly the supported housing features.",
                    "missing_features": missing,
                    "unknown_features": extra,
                }
            ), 400

        values = []
        for name in FEATURE_NAMES:
            value = features[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return jsonify(
                    {"error": "Feature values must be finite numbers.", "feature": name}
                ), 400
            try:
                numeric_value = float(value)
            except OverflowError:
                numeric_value = math.inf
            if not math.isfinite(numeric_value):
                return jsonify(
                    {"error": "Feature values must be finite numbers.", "feature": name}
                ), 400
            values.append(numeric_value)

        try:
            artifact = load_model(model_path)
        except FileNotFoundError:
            app.logger.exception("Model file was not found: %s", model_path)
            return jsonify({"error": "The trained model is not available."}), 503

        if artifact["feature_names"] != list(FEATURE_NAMES):
            app.logger.error("Model feature schema does not match the API schema.")
            return jsonify({"error": "The model feature schema is incompatible."}), 503

        prediction = artifact["model"].predict([values])[0]
        prediction_usd = round(float(prediction) * artifact["target_scale"], 2)
        return jsonify(
            {
                "prediction_usd": prediction_usd,
                "currency": "USD",
                "prediction_description": (
                    "Estimated median house value for the supplied California "
                    "census-block features."
                ),
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
