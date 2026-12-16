# Release a shared FastAPI and Streamlit image

The optional GHCR workflow builds one Linux amd64 runtime from docker/Dockerfile.
It reuses the base Compose service commands, health checks and database volume.
Airflow, Grafana, Prometheus, Alertmanager and Mailpit keep their existing images.
This publishes an application image. Hosting and rollout are separate operations.

## What runs

- Pull requests into main, pushes to main and manual dry runs build and test the
  image without registry login or a release archive. Existing Python CI runs separately.
- The default repository variable GHCR_AUTO_PUBLISH is unset. Leave it unset
  for manual releases. On main only, a checked manual publish input or a push
  with the repository variable set to true requests publication.
- A release first runs the Python 3.13 regression suite with MLflow, builds
  the image once, verifies both services run that image as UID 10001, waits
  for health and submits a two-row batch into disposable CI storage.
- A one-day GitHub Actions artifact transfers the tested image to a separate job.
  Only the publishing job requests packages: write. It verifies the loaded image
  ID, logs in with the built-in GITHUB_TOKEN, pushes the full SHA tag, pulls by
  registry digest and checks the image ID again. The job summary records the digest.
  No PAT is needed in repository secrets. Rerun all jobs if the artifact expires.
- The workflow gates its own release checks. For other required CI checks,
  protect main and wait for the relevant workflows before manual publishing.

## Before enabling publication

Review redistribution rights and sensitivity of the code, data/cloud_dataset.csv,
outputs/serving_bundle.pkl, figures and reports. They are copied into the image.
The release artifact can be downloaded by readers with Actions access, including
signed-in users on public repositories, independently of package visibility.
Use a private repository for private build artifacts. Review the package visibility
and Actions access before sharing it. This workflow never changes visibility.
The image name uses the repository running the workflow, including in a fork.
If the package already exists, grant this repository Actions write access in
package settings. Review organization policy if the workflow is denied.

## Local dry run in PowerShell

From the project root with Docker Desktop running, check that ports 18000
and 18501 are free. Use a separate Compose project to protect development data.

    $registry = @("-p","cloud-ghcr-check","-f","docker/docker-compose.yml","-f","docker/docker-compose.ghcr.yml")
    $env:CLOUD_APP_IMAGE = "cloud-anomaly:ghcr-check"
    $env:API_PORT = "18000"
    $env:DASHBOARD_PORT = "18501"
    docker compose @registry config --quiet
    docker build -f docker/Dockerfile -t $env:CLOUD_APP_IMAGE .
    docker compose @registry up -d --no-build --pull never --wait --wait-timeout 240 backend streamlit
    docker compose @registry exec -T streamlit python -m scripts.docker_smoke
    docker compose @registry down

Use a fresh terminal for these overrides. A successful smoke test prints a
request ID. The temporary project keeps its own volume. Avoid deleting any
volume containing data you need. No registry credentials are needed here.

## First release

1. Merge the reviewed workflow into main after CI passes. Confirm that the
   dry-run verify job succeeds and publish is skipped.
2. In Actions select GHCR application image, then Run workflow, choose main
   and check the publish input. Run only after the content review above.
3. Copy the verified ghcr.io/owner/repo@sha256:... reference from the summary.
   That digest identifies the exact release. Rebuilding the same commit may
   update the SHA tag because the base image and OS packages can change.
4. Optionally create an Actions repository variable GHCR_AUTO_PUBLISH with
   value true to publish future pushes to main. Delete it to disable automation.

## Use a release or roll back

For private pulls, sign into ghcr.io with your GitHub username and a personal
access token (classic) scoped to read:packages with access to the package.
Use the interactive password prompt. Never commit or paste credentials into logs.

    docker login ghcr.io -u YOUR_GITHUB_USERNAME
    $env:CLOUD_APP_IMAGE = Read-Host "Paste the verified digest reference"
    docker pull $env:CLOUD_APP_IMAGE
    docker compose @registry up -d --no-build --pull never --wait backend streamlit

Use the isolated project and ports defined above for verification. To roll back,
repeat with a previously verified digest after checking database compatibility.
The image does not restore database contents. The workflow uses no latest tag.

References:
- https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images
- https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry
