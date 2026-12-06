# One image for every service of the fraud platform; each Deployment picks its entrypoint.
FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/Khoro2001/realtime-fraud-detection-platform"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY fraud/ fraud/
COPY services/ services/
COPY sql/ sql/
# PaySim calibration is downloaded and hash-checked at build time, so pods start without internet access
RUN python -c "from fraud import paysim; paysim.fetch()"
RUN useradd --uid 10001 --no-create-home app
USER 10001
EXPOSE 8000
