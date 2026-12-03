# Same result as the devcontainer-trt
# stage in docker/tensorrt/Dockerfile.amd64, but installed straight onto the
# already built devcontainer image so no separate wheel layer is stored.
FROM frigate-devcontainer:latest AS devcontainer

COPY docker/tensorrt/requirements-amd64.txt /tmp/requirements-tensorrt.txt
COPY docker/main/requirements-wheels.txt /tmp/requirements-wheels.txt

# Constraint files cannot contain extras, so drop those lines first
RUN sed -i '/\[.*\]/d' /tmp/requirements-wheels.txt \
    && pip3 uninstall -y --break-system-packages onnxruntime \
    && pip3 install --break-system-packages --no-cache-dir -U \
        -c /tmp/requirements-wheels.txt -r /tmp/requirements-tensorrt.txt \
    && rm /tmp/requirements-tensorrt.txt /tmp/requirements-wheels.txt

ENV FRIGATE_IMAGE_VARIANT=tensorrt
COPY docker/tensorrt/detector/rootfs/etc/ld.so.conf.d /etc/ld.so.conf.d
RUN ldconfig
