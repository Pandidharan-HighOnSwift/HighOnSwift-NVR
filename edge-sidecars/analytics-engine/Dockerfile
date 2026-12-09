FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DB_PATH=/data/analytics.db \
    REID_MODEL_PATH=/models/osnet_x0_25.onnx \
    FACE_HIDDEN_MODEL_PATH=/models/face_detection_yunet_2023mar.onnx \
    PLATE_DETECTOR_PATH=/models/plate_detector.onnx

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY anpr.py app.py face_hidden.py formatter.py reid.py store.py ./

# the database folder is writable by the non-root user
RUN mkdir /data && chown 1000:1000 /data
VOLUME /data

USER 1000:1000

EXPOSE 8000

CMD ["uvicorn", "app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
