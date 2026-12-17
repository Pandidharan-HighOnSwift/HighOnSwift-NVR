# Dummy 4-channel RTSP DVR, for local testing only. Debian's FFmpeg is a GPL
# build (libx264), so this image must not ship with the product.
FROM bluenviron/mediamtx:1.22.1 AS mediamtx

FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=mediamtx /mediamtx /usr/local/bin/mediamtx

WORKDIR /app
COPY mediamtx.yml stream_channels.py ./

EXPOSE 554
USER nobody
CMD ["python3", "-u", "stream_channels.py"]
