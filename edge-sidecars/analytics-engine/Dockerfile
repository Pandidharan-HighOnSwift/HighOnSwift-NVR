FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/data \
    DB_PATH=/data/analytics.db \
    REID_MODEL_PATH=/models/osnet_x0_25.onnx \
    FACE_HIDDEN_MODEL_PATH=/models/face_detection_yunet_2023mar.onnx \
    PLATE_DETECTOR_PATH=/models/plate_detector.onnx

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY anpr.py app.py face_hidden.py face_matcher.py formatter.py reid.py \
    remote_client.py store.py ./

# the database folder is writable by the non-root user
RUN mkdir /data && chown 1000:1000 /data
VOLUME /data

# Docker creates a missing bind-mounted folder as root, which hides the ownership
# set above. So the container starts as root only to hand /data to uid 1000, then
# drops to that user before running the service. The enrolled faces are mounted
# read-only, so they are left out: changing their owner would fail.
ENTRYPOINT ["sh", "-c", "find /data -path /data/enrolled_faces -prune -o -exec chown -h 1000:1000 {} + && exec setpriv --reuid=1000 --regid=1000 --clear-groups \"$@\"", "entrypoint"]

EXPOSE 8000

CMD ["uvicorn", "app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
