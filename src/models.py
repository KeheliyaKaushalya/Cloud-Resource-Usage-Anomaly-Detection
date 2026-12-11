from __future__ import annotations

from pathlib import Path

import joblib
from src.paths import OUTPUTS_DIR


def load_model(path: str | Path = OUTPUTS_DIR / "model_results.pkl"):
	"""Load the saved model bundle produced by notebook training."""
	results = joblib.load(path)
	model_bundle = results.get("Random Forest")
	if not model_bundle or "model" not in model_bundle:
		raise ValueError("Random Forest model not found in saved results")
	return model_bundle["model"]
