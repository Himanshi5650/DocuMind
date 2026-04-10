FROM python:3.11-slim

# Install system dependencies
# tesseract-ocr: OCR engine for scanned images
# libgl1: required by OpenCV (used by some image libs)
# gcc: needed to compile some Python packages
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libgl1-mesa-glx \
    gcc \
    && rm -rf /var/lib/apt/lists/*   # clean up to keep image small

WORKDIR /app

# Copy requirements first — Docker caches this layer
# If requirements.txt doesn't change, Docker reuses the cache
# and skips pip install (much faster rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY . .

EXPOSE 8000