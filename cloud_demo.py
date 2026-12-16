"""Public Streamlit entry point. No HTTP server, history or uploaded files."""
from datetime import datetime, timedelta

START = datetime(2025, 7, 1, 10, 30)
PRESETS = {
    "Web traffic": ("Web_Service", 35, 48, 80, 120),
    "Heavy compute": ("Crypto_Mining", 98, 95, 900, 850),
}


def reading(workload, cpu, memory, disk, network, minute=0):
    return dict(CPU_Usage=float(cpu), Memory_Usage=float(memory), Disk_IO=float(disk),
                Network_IO=float(network), Workload_Type=workload, User_ID="demo_user",
                timestamp=START + timedelta(minutes=minute))


def scenario(workload):
    return [reading(workload, *(PRESETS["Heavy compute" if 8 <= i < 16 else "Web traffic"][1:]), minute=i)
            for i in range(24)]


def batch_rows(service, workload):
    sample = scenario(workload)
    result = service.predict_batch(sample)
    rows = result["results"]
    if [row["index"] for row in rows] != list(range(len(sample))):
        raise ValueError("Unexpected batch ordering")
    return [dict(**item, prediction=row["prediction"],
                 anomaly_probability=row["anomaly_probability"],
                 decision_threshold=row["decision_threshold"])
            for item, row in zip(sample, rows)]


def load_service():
    from backend.prediction_service import PredictionService
    from src.models import load_serving_bundle
    # Use only the repository bundle, even if a local registry is configured.
    return PredictionService(load_serving_bundle())


def single(st, service, workloads):
    preset = st.radio("Starting values", list(PRESETS), horizontal=True)
    kind, cpu, mem, disk, net = PRESETS[preset]
    # Changing a control clears the previous output on rerun.
    workload = st.selectbox("Workload", workloads,
                            index=workloads.index(kind) if kind in workloads else 0, key=preset)
    left, right = st.columns(2)
    cpu = left.slider("CPU usage (%)", 0, 100, cpu, key="cpu" + preset)
    mem = right.slider("Memory usage (%)", 0, 100, mem, key="mem" + preset)
    disk = left.slider("Disk I/O", 0, 1000, disk, key="disk" + preset)
    net = right.slider("Network I/O", 0, 1000, net, key="net" + preset)
    explain = st.checkbox("Explain this prediction with TreeSHAP")
    if not st.button("Run prediction", type="primary"):
        return
    result = service.predict(reading(workload, cpu, mem, disk, net), explain=explain)
    a, b, c = st.columns(3)
    a.metric("Classification", "Anomaly" if result["prediction"] else "Normal")
    b.metric("Anomaly score", f"{result['anomaly_probability']:.2%}")
    c.metric("Decision threshold", f"{result['decision_threshold']:.2%}")
    st.caption("Single readings have no preceding history. Rolling standard deviation starts at zero.")
    if explain:
        detail = result["explanation"]
        st.subheader("What changed the score?")
        st.write(f"TreeSHAP baseline {detail['baseline_probability']:.2%}. "
                 "Positive contributions raise the score. Negative ones lower it.")
        ranked = sorted(detail["contributions"], key=lambda row: -abs(row["shap_value"]))
        st.table([{"Model feature": row["feature"],
                   "Change (percentage points)": f"{100 * row['shap_value']:+.3f}"} for row in ranked])


def batch(st, service, workloads):
    import pandas as pd
    st.write("Follow one simulated user through eight minutes of steady traffic, "
             "eight minutes of heavy load and eight minutes of recovery.")
    workload = st.selectbox("Workload", workloads,
                            index=workloads.index("Web_Service") if "Web_Service" in workloads else 0)
    frame = pd.DataFrame(batch_rows(service, workload))
    st.metric("Readings flagged", f"{int(frame.prediction.sum())} of 24")
    st.line_chart(frame.set_index("timestamp")[["anomaly_probability", "decision_threshold"]])
    st.dataframe(frame, hide_index=True)
    st.download_button("Download results", frame.to_csv(index=False), "demo_predictions.csv", "text/csv")


def main():
    import streamlit as st
    st.set_page_config(page_title="Cloud anomaly detection", layout="centered")
    st.caption("CLOUD TELEMETRY   /   RANDOM FOREST")
    st.title("Cloud resource anomaly detection")
    st.write("Adjust a simulated workload or explore how the model responds to a spike in demand.")
    st.caption("Synthetic inputs only · No saved prediction history · Experimental model")
    try:
        service = st.cache_resource(show_spinner="Loading the trained model…")(load_service)()
        workloads = list(service.workload_types)
        mode = st.radio("Experiment", ["Single reading", "24-minute batch"], horizontal=True)
        if mode == "Single reading":
            single(st, service, workloads)
        else:
            batch(st, service, workloads)
    except Exception:
        import logging
        logging.exception("Cloud demo failed")
        st.error("The demo could not complete this request. Please retry or contact the maintainer.")
        return
    st.divider()
    st.caption("The model uses the repository’s fitted preprocessing and validation-selected threshold. "
               "Results on simulated data do not establish performance on real infrastructure.")


if __name__ == "__main__":
    main()
