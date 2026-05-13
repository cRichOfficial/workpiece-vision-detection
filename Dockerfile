# Use Debian Bookworm Slim for better integration with Raspberry Pi repositories
FROM debian:bookworm-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# Install system dependencies and Raspberry Pi repository
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg \
    python3-full \
    python3-pip \
    python3-dev \
    cmake \
    gcc \
    g++ \
    make \
    && curl -fsSL https://archive.raspberrypi.org/debian/raspberrypi.gpg.key | gpg --dearmor -o /etc/apt/trusted.gpg.d/raspberrypi.gpg \
    && echo "deb http://archive.raspberrypi.org/debian/ bookworm main" > /etc/apt/sources.list.d/raspberrypi.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    libcamera-dev \
    libcamera-apps-lite \
    python3-picamera2 \
    libcap2-bin \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install Python dependencies
# We use --break-system-packages because we are in a container and want to use the system python
RUN python3 -m pip install --no-cache-dir -r requirements.txt --break-system-packages

# Copy the rest of the application code into the container
COPY . .

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application using system python3
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
