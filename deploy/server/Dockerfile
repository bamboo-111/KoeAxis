# Template only: validate with a release staging directory plus deploy/server/requirements-server.txt.
# Build from a verified staging context (never use the unfiltered repository root).
FROM python:3.12-slim

ENV OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1

COPY deploy/server/requirements-server.txt /tmp/requirements-server.txt

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0 \
    && pip install --no-cache-dir -r /tmp/requirements-server.txt \
    && rm -f /tmp/requirements-server.txt
# json-repair comes from the isolated release site under module-registry/real_chain_runner/resources/.
# MFA is a separate operator-provisioned installation, NOT installed here.
# Mount its executable and data at /opt/koeaxis/mfa read-only after validating Linux dependencies.
RUN useradd --create-home --uid 10001 koeaxis \
    && mkdir -p /opt/koeaxis/runs/experiments \
    && chown -R koeaxis:koeaxis /opt/koeaxis
WORKDIR /opt/koeaxis
COPY --chown=koeaxis:koeaxis . /opt/koeaxis/
USER koeaxis
ENTRYPOINT ["python", "-B", "-m", "modules.official.workflow_job.job_runner"]
# Supply --config and a fresh --output at runtime; this executes the official chain.
