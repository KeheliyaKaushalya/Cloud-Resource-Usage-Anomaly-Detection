"""Streamlit pages for backend-served predictions and persisted history."""
import pandas as pd
import streamlit as st

from dashboard.api_client import APIClient, APIError
from dashboard.history import HistoryNavigator
from dashboard.batch import (CSVInputError, MAX_CSV_BYTES, RESULT_FIELDS, HISTORY_FIELDS,
                             parse_upload, template_csv, batch_rows, history_rows, csv_bytes)
from backend.config import MAX_BATCH_SIZE


def show_error(error):
    st.error(str(error))
    if error.issues:
        st.write("Rejected fields:")
        for issue in error.issues:
            st.text(issue)
    if error.outcome_unknown:
        st.warning("The prediction may already have been stored. Check Prediction History before submitting again. No automatic retry was made.")


def connect():
    try:
        client = APIClient()
    except APIError as error:
        show_error(error)
        return None
    # Do not reuse state/results if an operator changes the API origin.
    if st.session_state.get("prediction_api_origin") != client.base_url:
        for key in ("live_saved", "live_metadata", "history_navigation", "history_detail", "batch_saved", "batch_metadata"):
            st.session_state.pop(key, None)
        st.session_state["prediction_api_origin"] = client.base_url
    st.caption(f"Backend: {client.base_url}")
    return client


def render_live_prediction():
    st.title("🎯 Live Cloud Anomaly Predictor")
    st.write("Submit a simulated reading to FastAPI. Successful predictions are stored by the backend.")
    client = connect()
    if client is None:
        return
    if st.button("Check API connection") or "live_metadata" not in st.session_state:
        st.session_state.pop("live_metadata", None)
        try:
            client.health()
            st.session_state["live_metadata"] = client.model_info()
        except APIError as error:
            show_error(error)
    info = st.session_state.get("live_metadata")
    if info is None:
        st.info("Start FastAPI with `python -m uvicorn backend.api:app --reload`, then check the connection.")
        return
    st.caption(f"Last successful connection check · Serving model: {info.model_type} · Threshold: {info.decision_threshold:.6f}")
    st.caption("Single readings use no preceding rolling history. These are experimental predictions, not operational guarantees.")
    with st.form("api_prediction_form"):
        left, right = st.columns(2)
        cpu = left.slider("CPU Usage (%)", 0.0, 100.0, 85.5, 0.1)
        memory = right.slider("Memory Usage (%)", 0.0, 100.0, 70.2, 0.1)
        disk = left.number_input("Disk I/O", min_value=0.0, max_value=1e12, value=150.3, step=0.1)
        network = right.number_input("Network I/O", min_value=0.0, max_value=1e12, value=90.1, step=0.1)
        workload = left.selectbox("Workload Type", info.workload_types)
        user_id = right.text_input("User ID", value="user_1", max_chars=128)
        timestamp = st.text_input("Reading timestamp (ISO 8601; naive values are UTC)", value="2025-07-01T10:30:00")
        explain = st.checkbox("Include SHAP explanation", value=True)
        submitted = st.form_submit_button("Predict Anomaly", type="primary")
    if submitted:
        # Explicit submission only; widget changes and navigation never repeat a POST.
        st.session_state.pop("live_saved", None)
        reading = {"CPU_Usage": cpu, "Memory_Usage": memory, "Disk_IO": disk,
                   "Network_IO": network, "Workload_Type": workload, "User_ID": user_id,
                   "timestamp": timestamp}
        try:
            with st.spinner("Requesting prediction..."):
                saved = client.predict(reading, explain=explain)
            st.session_state["live_saved"] = (reading, saved)
        except APIError as error:
            show_error(error)
    previous = st.session_state.get("live_saved")
    if previous is not None:
        reading, saved = previous
        result = saved.result
        st.subheader("Last confirmed prediction")
        if result.prediction == 1:
            st.error("ANOMALY")
        else:
            st.success("NORMAL")
        a, b, c = st.columns(3)
        a.metric("Anomaly probability estimate", f"{result.anomaly_probability:.2%}")
        b.metric("Returned-class probability", f"{result.confidence:.2%}")
        c.metric("Decision threshold", f"{result.decision_threshold:.6f}")
        st.caption("Probability estimates are not calibrated measures of reliability.")
        st.text(f"Saved request ID: {saved.request_id}")
        st.caption("The backend confirmed persistence. Use this request ID in Prediction History.")
        with st.expander("Submitted reading"):
            st.json(reading)
        if result.explanation is not None:
            explanation = result.explanation
            st.subheader("Why this reading received this score")
            st.caption("Local TreeSHAP contributions to the anomaly probability, not causal effects.")
            st.metric("Tree-path baseline probability", f"{explanation.baseline_probability:.2%}")
            frame = pd.DataFrame([item.model_dump() for item in explanation.contributions])
            frame["Contribution (percentage points)"] = frame["shap_value"] * 100
            frame = frame.sort_values("shap_value", key=lambda x: x.abs(), ascending=False)
            st.bar_chart(frame.set_index("feature")["Contribution (percentage points)"])
            st.dataframe(frame[["feature", "transformed_value", "Contribution (percentage points)"]],
                         hide_index=True, use_container_width=True)
            st.caption("Positive values raise the anomaly score; negative values lower it. Baseline plus all contributions reconstructs the score. Classification uses the separate decision threshold.")
            st.caption("Values are model inputs after scaling, encoding and feature engineering. The baseline reflects fitted tree paths, including training resampling; it is not a production anomaly prevalence. Single-reading history is request-local.")
            st.caption("Explanations are shown for this confirmed live result only; they are not stored in prediction history.")
        with st.expander("Global model feature importance (not an individual explanation)"):
            if result.feature_importance:
                st.bar_chart(pd.Series(result.feature_importance, name="Importance"))


def render_prediction_history():
    st.title("Prediction History")
    st.caption("Committed backend predictions, newest event IDs first. Counts refer to the displayed page only.")
    client = connect()
    if client is None:
        return
    nav = st.session_state.setdefault("history_navigation", HistoryNavigator())
    with st.form("history_filter_form"):
        a, b = st.columns(2)
        user = a.text_input("User ID filter", max_chars=128)
        label = b.selectbox("Prediction type", ["All", "Normal", "Anomaly"])
        request_id = a.text_input("Request ID filter", max_chars=32)
        limit = b.selectbox("Page size", [10, 25, 50, 100], index=2)
        submitted = st.form_submit_button("Search / refresh", type="primary")
    if submitted:
        try:
            filters = {"limit": limit, "user_id": user.strip() or None,
                       "prediction": {"All": None, "Normal": 0, "Anomaly": 1}[label],
                       "request_id": request_id.strip() or None}
            nav.search(client, **filters)
            st.session_state.pop("history_detail", None)
        except APIError as error:
            show_error(error)
    if nav.page is not None:
        a, b = st.columns(2)
        try:
            if a.button("Previous page", disabled=len(nav.cursors) <= 1):
                nav.previous(client)
            if b.button("Next page", disabled=nav.page.next_before_id is None):
                nav.next(client)
        except APIError as error:
            show_error(error)
        items = nav.page.items
        st.caption(f"Last loaded results · Page {len(nav.cursors)} · {len(items)} records · {sum(r.prediction for r in items)} anomalies")
        st.write("Applied filters:", nav.filters)
        if items:
            frame = pd.DataFrame([r.model_dump(mode="json") for r in items])
            frame["classification"] = frame["prediction"].map({0: "Normal", 1: "Anomaly"})
            columns = ["id", "recorded_at", "reading_timestamp", "user_id", "workload_type", "classification",
                       "anomaly_probability", "decision_threshold", "request_id", "request_index", "model_name"]
            st.dataframe(frame[columns], use_container_width=True, hide_index=True)
            st.download_button("Download displayed history page (CSV)",
                               data=csv_bytes(history_rows(items), HISTORY_FIELDS),
                               file_name="prediction_history_page.csv", mime="text/csv")
        else:
            st.info("No predictions match these filters.")
    else:
        st.info("Choose filters and select Search / refresh to load history.")
    st.subheader("Look up a prediction record")
    with st.form("history_detail_form"):
        event_id = st.text_input("Prediction record ID")
        lookup = st.form_submit_button("Load record")
    if lookup:
        st.session_state.pop("history_detail", None)
        try:
            if not event_id.isascii() or not event_id.isdecimal() or len(event_id) > 19:
                raise APIError("Enter a positive integer prediction record ID.")
            st.session_state["history_detail"] = client.prediction_detail(int(event_id))
        except APIError as error:
            show_error(error)
    detail = st.session_state.get("history_detail")
    if detail is not None:
        st.caption(f"Last loaded record: {detail.id}")
        st.json(detail.model_dump(mode="json"))



def render_batch_prediction():
    st.title("Batch Prediction")
    st.write("Upload a CSV of simulated resource readings. The backend validates and saves one complete batch.")
    st.caption(f"1–{MAX_BATCH_SIZE:,} data rows, UTF-8 CSV, maximum {MAX_CSV_BYTES // (1024 * 1024)} MiB. No automatic splitting. Rolling history is limited to this request.")
    client = connect()
    if client is None:
        return
    if st.button("Check batch API connection") or "batch_metadata" not in st.session_state:
        st.session_state.pop("batch_metadata", None)
        try:
            client.health()
            st.session_state["batch_metadata"] = client.model_info()
        except APIError as error:
            show_error(error)
    info = st.session_state.get("batch_metadata")
    if info is not None:
        st.caption(f"Last successful connection check · Serving model: {info.model_type}")
        st.download_button("Download example input CSV", template_csv(info.workload_types[0]),
                           file_name="batch_input_template.csv", mime="text/csv")
        st.caption("Required columns: CPU_Usage, Memory_Usage, Disk_IO, Network_IO, Workload_Type, User_ID, timestamp (or Timestamp). Remove any Anomaly_Label or other extra columns.")
        uploaded = st.file_uploader("Upload readings", type=["csv"], key="batch_upload")
        readings = None
        if uploaded is not None:
            try:
                if uploaded.size > MAX_CSV_BYTES:
                    raise CSVInputError(["CSV exceeds the 2 MiB limit."])
                readings = parse_upload(uploaded.getvalue(), info.workload_types)
                st.success(f"Validated {len(readings)} readings. Ready for explicit submission.")
                st.dataframe(pd.DataFrame(readings).head(10), use_container_width=True, hide_index=True)
                st.caption("Preview: first 10 input rows; timestamps normalized to UTC.")
            except CSVInputError as error:
                st.error("The CSV was rejected. No predictions submitted.")
                for issue in error.issues:
                    st.text(issue)
        if st.button("Predict and save batch", type="primary", disabled=readings is None):
            st.session_state.pop("batch_saved", None)
            try:
                with st.spinner("Submitting batch..."):
                    saved = client.predict_batch(readings)
                st.session_state["batch_saved"] = (uploaded.name, readings, saved)
            except APIError as error:
                show_error(error)
    else:
        st.info("Start FastAPI, then check the connection. Previously confirmed results remain available below.")
    previous = st.session_state.get("batch_saved")
    if previous is not None:
        filename, readings, saved = previous
        st.subheader("Last confirmed batch")
        st.text(f"Input file: {filename}")
        st.text(f"Saved request ID: {saved.request_id}")
        a, b, c = st.columns(3)
        a.metric("Readings", saved.result.total)
        b.metric("Anomalies", saved.result.anomalies_detected)
        c.metric("Normal", saved.result.total - saved.result.anomalies_detected)
        rows = batch_rows(readings, saved)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.download_button("Download full batch results (CSV)", csv_bytes(rows, RESULT_FIELDS),
                           file_name=f"batch_predictions_{saved.request_id}.csv", mime="text/csv")
        st.caption("All submitted rows are included in original order. Text resembling spreadsheet formulas is escaped in CSV exports. Use the request ID in Prediction History to inspect stored records.")
