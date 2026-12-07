# Fleet agent for HighOnSwift Edge Boxes:
#
#   docker build -f edge-sidecars/fleet-agent/Dockerfile .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# smartctl (smartmontools, GPL-2.0) runs as a separate program, never linked
RUN apt-get update \
    && apt-get install -y --no-install-recommends smartmontools \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    pyyaml==6.0.4 \
    requests==2.34.2 \
    websockets==17.4

WORKDIR /app

COPY edge-sidecars/fleet-agent/health.py \
     edge-sidecars/fleet-agent/media_bridge.py \
     edge-sidecars/fleet-agent/agent.py \
     ./

# root, because smartctl needs raw disk access. docker-compose.edge.yml drops
# every capability except the few the agent needs.
CMD ["python", "agent.py"]
