#!/usr/bin/env bash
# Provision KoeAxis runtime on a Linux host with micromamba. Logs to /opt/koeaxis/install.log.
set -euo pipefail
cd /opt/koeaxis
export MAMBA_ROOT_PREFIX=/opt/koeaxis/mamba
mkdir -p "$MAMBA_ROOT_PREFIX" bin
if [ ! -x bin/micromamba ]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2
  python3 -c "import tarfile;tarfile.open('/tmp/mm.tar.bz2').extract('bin/micromamba','/opt/koeaxis')"
  chmod +x bin/micromamba
fi
echo "[1/5] mfa env"
bin/micromamba create -y -q -n mfa -c conda-forge python=3.13 montreal-forced-aligner=3.4.0 spacy=3.8.14 sudachipy=0.6.11 sudachidict-core=20260116
echo "[2/5] chain env"
bin/micromamba create -y -q -n chain -c conda-forge python=3.12 ffmpeg git
echo "[3/5] torch cpu"
"$MAMBA_ROOT_PREFIX/envs/chain/bin/pip" install --no-cache-dir torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
echo "[4/5] requirements"
"$MAMBA_ROOT_PREFIX/envs/chain/bin/pip" install --no-cache-dir -r /opt/koeaxis/deploy/requirements-server.txt
echo "[5/5] distributions the resource manifest requires, installed without dependencies"
# qwen-asr would pull flask/gradio/qwen-omni-utils (unused); json-repair 0.59.5 is for the stage workers
# (the launcher uses its own isolated 0.58.3 copy from the release archive).
"$MAMBA_ROOT_PREFIX/envs/chain/bin/pip" install --no-cache-dir --no-deps qwen-asr==0.0.6 json-repair==0.59.5
# Remove pip build leftovers (they were ~1.3G in /tmp on vps1)
rm -rf /tmp/pip-*
echo INSTALL_DONE
