# Template only: not built or validated; not production-ready.
# Use -f deploy/server/Dockerfile with a VERIFIED release staging directory as
# the build context. The context must contain only manifest-listed release files,
# with their repository-relative paths; never use the repository root as context.
FROM python:3.12-slim

ENV OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchaudio \
    && pip install --no-cache-dir transformers numpy soundfile silero-vad audio-separator pyannote-onnx onnxruntime tqdm orjson typing-extensions httpx fugashi unidic-lite requests filelock psutil
# The second pip list mirrors requirements-server.txt; reconcile both after
# dependency closure analysis. json-repair comes from the isolated release site.
# MFA is a separate operator-provisioned installation, NOT installed here: its
# compatible version is unknown. Mount its executable and data at /opt/koeaxis/mfa
# read-only after independently validating Linux/Python and native dependencies.
RUN useradd --create-home --uid 10001 koeaxis \
    && mkdir -p /opt/koeaxis/runs/experiments \
    && chown -R koeaxis:koeaxis /opt/koeaxis
WORKDIR /opt/koeaxis
COPY --chown=koeaxis:koeaxis . /opt/koeaxis/
USER koeaxis
ENTRYPOINT ["python", "-B", "-m", "modules.official.workflow_job.job_runner"]
# Supply --config and a fresh --output at runtime; this executes the official chain.
