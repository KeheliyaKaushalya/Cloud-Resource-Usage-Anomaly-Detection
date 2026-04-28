from __future__ import annotations

import joblib


def load_model(path: str = "outputs/model_results.pkl"):
	"""Load the saved model bundle produced by notebook training."""
	results = joblib.load(path)
	model_bundle = results.get("Random Forest")
	if not model_bundle or "model" not in model_bundle:
		raise ValueError("Random Forest model not found in saved results")
	return model_bundle["model"]
