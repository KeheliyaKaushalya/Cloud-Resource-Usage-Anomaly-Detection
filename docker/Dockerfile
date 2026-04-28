FROM python:3.11.19-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 \
	PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
	&& apt-get upgrade -y \
	&& apt-get install -y --no-install-recommends build-essential gcc \
	&& rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
	&& python -m pip install --target /install -r requirements.txt

FROM gcr.io/distroless/python3-debian12:nonroot

ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1 \
	PYTHONPATH=/install \
	HOME=/tmp

WORKDIR /app

COPY --from=builder /install /install
COPY . /app

EXPOSE 8501

CMD ["python3", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
