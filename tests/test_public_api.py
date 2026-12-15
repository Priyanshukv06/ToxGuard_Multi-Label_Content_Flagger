"""Checks the public inference boundaries without loading large model artifacts."""

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models import BatchPredictRequest, PredictRequest
from app.security import PublicInferenceGuard


class RequestSchemaTests(unittest.TestCase):
    def test_text_and_batch_bounds(self):
        for payload in ({"text": " "}, {"text": "x" * 4001}, {"text": "x", "model_choice": "unknown"}):
            with self.assertRaises(ValueError):
                PredictRequest(**payload)
        for texts in ([], ["x"] * 51, ["x" * 4000] * 6, [" "]):
            with self.assertRaises(ValueError):
                BatchPredictRequest(texts=texts)
        self.assertEqual(len(BatchPredictRequest(texts=["one", "two"]).texts), 2)


class InferenceGuardTests(unittest.TestCase):
    @staticmethod
    def client(**limits):
        app = FastAPI()
        app.add_middleware(PublicInferenceGuard, **limits)

        @app.post("/api/v1/predict")
        async def predict(payload: dict):
            return payload

        return TestClient(app)

    def test_body_limit_with_and_without_content_length(self):
        with self.client(max_body_bytes=40) as client:
            self.assertEqual(client.post("/api/v1/predict", json={"text": "x"}).status_code, 200)
            self.assertEqual(client.post("/api/v1/predict", json={"text": "x" * 100}).status_code, 413)
            chunks = (piece for piece in (b'{"text":"', b'x' * 50, b'"}'))
            self.assertEqual(client.post("/api/v1/predict", content=chunks).status_code, 413)

    def test_global_request_quota(self):
        with self.client(requests_per_minute=2) as client:
            self.assertEqual(client.post("/api/v1/predict", json={"text": "a"}).status_code, 200)
            self.assertEqual(client.post("/api/v1/predict", json={"text": "b"}).status_code, 200)
            self.assertEqual(client.post("/api/v1/predict", json={"text": "c"}).status_code, 429)


if __name__ == "__main__":
    unittest.main()
