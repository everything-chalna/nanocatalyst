#!/bin/bash
# Catalyst Transformer — TPU VM Setup Script
# Run this on the TPU VM after SSH-ing in.
#
# Prerequisites:
#   gcloud compute tpus tpu-vm ssh <tpu-name> --zone=<zone>

set -euo pipefail

BUCKET="${GCS_BUCKET:?Set GCS_BUCKET env var (e.g., gs://my-catalyst-bucket)}"

echo "=== 1. Install JAX (TPU) ==="
pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

echo "=== 2. Install project dependencies ==="
pip install flax optax orbax-checkpoint gcsfs tokenizers pyarrow

echo "=== 3. Clone project code ==="
if [ ! -d ~/nanocatalyst ]; then
    echo "Copy project files to TPU VM:"
    echo "  gcloud compute tpus tpu-vm scp --recurse ./projects/nanocatalyst <tpu>:~/nanocatalyst"
fi

echo "=== 4. Upload data to GCS ==="
echo "Run these from your local machine if not already done:"
echo "  gsutil -m cp data/tokenized_v3/*.parquet ${BUCKET}/catalyst/data_v3/"
echo "  gsutil -m cp -r data/tokenizer_v3 ${BUCKET}/catalyst/tokenizer_v3/"

echo "=== 5. Verify GCS data ==="
gsutil ls "${BUCKET}/catalyst/" || echo "GCS bucket not accessible. Upload data first."

echo "=== Setup complete ==="
echo "Next: python -m catalyst.train --depth 8 --data data/tokenized_v3 --tokenizer data/tokenizer_v3"
