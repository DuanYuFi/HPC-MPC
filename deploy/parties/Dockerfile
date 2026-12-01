ARG BASE=ubuntu:24.04
FROM ${BASE}
RUN command -v python3 || (apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*)
WORKDIR /opt/gpu-mpc/src
COPY me plan_set.py party_network.py ./
COPY plan-worker ../build/me/plan-worker
COPY libcudart.so.12 /usr/local/lib/libcudart.so.12
ENV LD_LIBRARY_PATH=/usr/local/lib
