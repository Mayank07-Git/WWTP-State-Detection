# ---------------------------------------------------------------------------
# One image for the whole project. docker-compose.yml starts it 4 ways
# (pipeline, OPC UA server, state client, dashboard) with different commands.
# ---------------------------------------------------------------------------

# 1. Start from an official, small Linux image that already has Python 3.12
FROM python:3.12-slim

# 2. Python settings: print logs immediately, no .pyc files; matplotlib without a screen
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

# 3. All project files live in /app inside the container
WORKDIR /app

# 4. Install the libraries first (this layer is cached, so code changes rebuild in seconds)
COPY requirements.txt .
RUN pip install -r requirements.txt

# 5. Copy our code. Data and outputs are NOT copied: they are mounted from your laptop at run time
COPY src/ src/

# 6. Run as a normal user, not root (good practice, relevant for OT security)
RUN useradd --create-home appuser && mkdir -p data outputs && chown -R appuser /app
USER appuser

# 7. Default command (docker-compose.yml overrides it per service)
CMD ["python", "src/pipeline.py"]
