# Sync sidecar for HighOnSwift Edge Boxes. Build from the repository root,
# because the event schema is shared with the Frigate image:
#
#   docker build -f edge-sidecars/sync-sidecar/Dockerfile .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/data

# paho-mqtt is used under EDL-1.0 (BSD-3-Clause), Pillow is MIT-CMU
RUN pip install --no-cache-dir \
    paho-mqtt==2.2.0 \
    pillow==13.0.0 \
    pydantic==2.14.4 \
    requests==2.34.2

WORKDIR /app

COPY frigate/highonswift/event_schema.py \
     edge-sidecars/sync-sidecar/priority_queue.py \
     edge-sidecars/sync-sidecar/sync_worker.py \
     ./

# the queue folder is writable by the non-root user
RUN mkdir /data && chown 1000:1000 /data

# Docker creates a missing bind-mounted folder as root, which hides the ownership
# set above. So the container starts as root only to hand /data to uid 1000, then
# drops to that user before running the service.
ENTRYPOINT ["sh", "-c", "chown -R 1000:1000 /data && exec setpriv --reuid=1000 --regid=1000 --clear-groups \"$@\"", "entrypoint"]

CMD ["python", "sync_worker.py"]
