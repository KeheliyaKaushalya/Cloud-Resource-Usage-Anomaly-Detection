"""Local TreeSHAP attributions for the fitted Random Forest anomaly probability."""
import numpy as np


METHOD = "tree_shap_path_dependent"
ADDITIVITY_ATOL = 1e-6


def explain_probability(model, frame, probability):
    """Explain exactly one already-transformed row, never refit preprocessing.

    RandomForestClassifier tree outputs in SHAP's raw mode are probabilities.
    Path-dependent weighting uses fitted tree sample counts (including the
    effects of training resampling), not a representative production baseline.
    """
    import shap  # Ordinary predictions do not import or initialize SHAP.
    from sklearn.ensemble import RandomForestClassifier

    if not isinstance(model, RandomForestClassifier) or len(frame) != 1:
        raise ValueError("Expected one row and a fitted Random Forest classifier")
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Expected binary anomaly classes 0 and 1")
    anomaly_index = int(np.flatnonzero(classes == 1)[0])
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                   model_output="raw")
    values = np.asarray(explainer.shap_values(frame, check_additivity=True), dtype=float)
    base = np.asarray(explainer.expected_value, dtype=float)
    if values.shape != (1, frame.shape[1], 2) or base.shape != (2,):
        raise ValueError("Unexpected TreeSHAP output dimensions")
    contributions = values[0, :, anomaly_index]
    baseline = float(base[anomaly_index])
    feature_values = frame.iloc[0].to_numpy(dtype=float)
    if (not np.isfinite(contributions).all() or not np.isfinite(feature_values).all()
            or not np.isfinite(baseline) or not 0 <= baseline <= 1
            or not np.isclose(baseline + contributions.sum(), probability,
                              atol=ADDITIVITY_ATOL, rtol=0)):
        raise ValueError("TreeSHAP did not reconstruct the anomaly probability")
    return {"method": METHOD, "baseline_probability": baseline,
            "contributions": [{"feature": name, "transformed_value": float(value),
                               "shap_value": float(contribution)}
                              for name, value, contribution in zip(frame.columns, feature_values, contributions)]}
