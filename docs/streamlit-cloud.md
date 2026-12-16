# Streamlit Community Cloud demo

Run from the project root in the same environment as the application.

    python -m pytest tests/test_cloud_demo.py tests/test_cloud_demo_runtime.py -q
    python -m streamlit run cloud_demo.py --server.address 127.0.0.1 --server.port 8502

Open http://localhost:8502. Run a single prediction, enable TreeSHAP and rerun.
Check the 24-minute batch chart and download the CSV. Expect 24 records with a
decision threshold and score. No particular anomaly count is guaranteed.

## Deployment

After CI passes and the PR is merged into your own main branch, sign in at
https://share.streamlit.io and create an app from GitHub. Select your fork,
branch main, file cloud_demo.py, Python 3.13 under Advanced settings.
Use the repository's root requirements.txt. Leave secrets empty. Confirm the
repository includes outputs/serving_bundle.pkl and data/cloud_dataset.csv.
Only deploy trusted code and artifacts. No GHCR, registry or database tokens
are needed. Keep the full app.py entry point for the Docker stack.

Test the URL from a private browser window before adding it to the README.
Check the app's visibility if visitors see a login prompt. Verify both modes,
the explanation table and the downloaded CSV. Check Manage app logs if startup
fails. Watch for dependency conflicts, missing files or memory limits. Never
disable bundle compatibility checks to force a deployment.

## Scope

The demo calls the same Random Forest service in-process. Only the loaded model
service is cached across sessions. The application does not write prediction
history. Inputs are bounded synthetic examples with a fixed demo identifier
and simulated timestamps. TreeSHAP explains one score at a time. The batch
uses one workload throughout so that the resource spike can be studied.
The demo deliberately excludes uploads, personal identifiers supplied by
visitors, API access, model promotion, Airflow and monitoring dashboards.
It does not exercise the GHCR deployment pipeline.
