# Use Python 3.12 slim as base image
FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Set WORKDIR to /app (This keeps the folder structure intact)
WORKDIR /app

ENV ENABLE_WEB_INTERFACE=true

# 3. Handle requirements
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# 4. Copy your project files directly to /app
# This makes the modules importable at the root level
COPY . /app/

# 5. Install the project itself to register the 'trading_env' alias
RUN pip install --no-cache-dir -e .

# 6. Set the Python path to /app
ENV PYTHONPATH=/app

# 6. Expose the port
EXPOSE 8000

# 7. Set the default command to run the server
CMD ["python", "-m", "uvicorn", "trading_env.app:app", "--host", "0.0.0.0", "--port", "8000"]