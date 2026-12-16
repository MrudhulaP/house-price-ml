import math
import unittest
from unittest.mock import patch

from app import create_app
from model_features import FEATURE_NAMES


class FakeModel:
    def predict(self, rows):
        assert rows == [[1.0] * len(FEATURE_NAMES)]
        return [2.5]


class PredictionEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()
        self.features = {name: 1 for name in FEATURE_NAMES}
        self.artifact = {
            "model": FakeModel(),
            "feature_names": list(FEATURE_NAMES),
            "target_scale": 100_000,
        }

    @patch("app.load_model")
    def test_predict_returns_price_in_dollars(self, load_model):
        load_model.return_value = self.artifact

        response = self.client.post("/predict", json={"features": self.features})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["prediction_usd"], 250_000)

    def test_predict_rejects_missing_unknown_and_non_finite_features(self):
        missing = dict(self.features)
        missing.pop(FEATURE_NAMES[0])
        extra = dict(self.features, Unknown=1)
        non_finite = dict(self.features, MedInc=math.nan)

        for features in (missing, extra, non_finite):
            with self.subTest(features=features):
                response = self.client.post(
                    "/predict", json={"features": features}
                )
                self.assertEqual(response.status_code, 400)

    def test_predict_reports_missing_model(self):
        with patch("app.load_model", side_effect=FileNotFoundError):
            response = self.client.post(
                "/predict", json={"features": self.features}
            )

        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
