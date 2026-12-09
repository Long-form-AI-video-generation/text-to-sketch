# Pretrained Sketchformer Assets

This document describes pretrained Sketchformer assets used by the native
PyTorch fine-tuning path.

The original CVPR continuous checkpoint is a TensorFlow checkpoint family, not
a single portable weight file. A usable pretrained source includes:

- `config.json`
- `weights/checkpoint`
- one or more `weights/*.index` files
- matching `weights/*.data-*` shard files
- optional evaluation plots under `plots/`

## Why This Exists Here

Native fine-tuning needs a reliable handoff from the original TensorFlow
checkpoint layout into the in-repo PyTorch model. Before implementing the
variable-by-variable conversion table, we need a stable way to answer:

- Is the pretrained directory present?
- Which checkpoints are available?
- Is the recommended checkpoint complete?
- Which architecture settings came from the original run?
- Are previous evaluation plots available for qualitative comparison?

## Inspect The Assets

```bash
python scripts/sketchformer/inspect_pretrained.py
```

The default root is:

```text
weights/pretrained/sketch-transformer-tf2-cvpr_tform_cont
```

Print JSON instead of a text report:

```bash
python scripts/sketchformer/inspect_pretrained.py --json
```

## Conversion

The tok-dict conversion is implemented in:

```text
scripts/sketchformer/convert_checkpoint.py
models/sketchformer/checkpoint_mapping.py
```

Use experiment `anime_tok_dict_long` for the 4096-token path. It preserves the
released bottleneck's 200-position padding and dense expander for short
drawings, and initializes the long-position residual to zero.

## Verify pretrained parity

Run the orchestration commands in the native PyTorch environment. Use a
separate TensorFlow CPU interpreter for the original checkout, without
installing PyTorch there. Use the released model config, checkpoint shards,
and tokenizer pickle from the original checkout. The dataset must be a
published tok-dict build encoded with that dictionary.

For a Python 3.11 CPU worker, use TensorFlow 2.15 and Keras 2.x; the
original Sketchformer code is not compatible with Keras 3:

```bash
TF_ENV="${HOME}/.venvs/sketchformer-tf"
python3.11 -m venv "${TF_ENV}"
"${TF_ENV}/bin/python" -m pip install \
  tensorflow-cpu==2.15.1 tensorflow-addons==0.23.0 'numpy<2' scikit-learn==1.3.2 \
  pillow pandas matplotlib 'slackclient>=2,<3' rdp svgwrite svglib reportlab \
  requests imageio scikit-image svgpathtools
```

```bash
TF_PYTHON="${TF_ENV}/bin/python"
ORIGINAL_ROOT="sketchformer"
RELEASE="weights/pretrained/sketch-transformer-tf2-cvpr_tform_tok_dict"
DICTIONARY="${ORIGINAL_ROOT}/prep_data/sketch_token/token_dict.pkl"
CODEBOOK="data/processed/sketch_token/codebook.npy"
CHECKPOINT="weights/pretrained/sketchformer_tok_dict_4096_identity.safetensors"
# Use the root of the published build you will train on.
DATASET_ROOT="data/processed/builds/centerline_4096_v1/tok-dict-4096"
AUDIT_DIR="evals/results/pretrained-audit"

tts-convert-sketchformer-checkpoint \
  --experiment anime_tok_dict_long \
  --source "${RELEASE}/weights/ckpt-12" \
  --original-token-dict "${DICTIONARY}" \
  --codebook-path "${CODEBOOK}" \
  --tf-python "${TF_PYTHON}" \
  --output "${CHECKPOINT}"

python -m scripts.sketchformer.tf_reference_export select \
  --data-root "${DATASET_ROOT}" --split valid --samples 8 \
  --original-dictionary "${DICTIONARY}" --codebook "${CODEBOOK}" \
  --input "${AUDIT_DIR}/short-input.npz"

tts-check-sketchformer-parity verify \
  --data-root "${DATASET_ROOT}" --input "${AUDIT_DIR}/short-input.npz" \
  --checkpoint "${CHECKPOINT}" --original-checkpoint "${RELEASE}/weights/ckpt-12" \
  --original-config "${RELEASE}/config.json" \
  --original-dictionary "${DICTIONARY}" --codebook "${CODEBOOK}" \
  --original-root "${ORIGINAL_ROOT}" --tf-python "${TF_PYTHON}" \
  --output-dir "${AUDIT_DIR}/parity"
```

`verify` runs both models on the same inputs and errs on disagreement at
non-padding positions. `compare` checks pre-existing exports numerically but
cannot verify which models ran. Do not use an archived-file comparison or a
synthetic fixture as the release gate.

## Audit the pretrained model by length

Use the same dataset root and converted checkpoint. The first pass picks one
stable example per populated length range. Regenerate older comparison
manifests with this command. Use an explicit cap at least as long as the
longest audited input so batch composition cannot change the allowed output
length.

```bash
python -m evals.benchmark_eval \
  --experiment anime_tok_dict_long --data-root "${DATASET_ROOT}" \
  --checkpoint "${CHECKPOINT}" --codebook-path "${CODEBOOK}" \
  --split valid --modes teacher-forced \
  --run-name baseline_teacher --output-dir "${AUDIT_DIR}"

python -m evals.long_sequence_eval \
  --benchmark-report "${AUDIT_DIR}/baseline_teacher_report.json" \
  --codebook-path "${CODEBOOK}" --prepare-comparison-manifest \
  --output "${AUDIT_DIR}/five_bins_manifest.json"

python -m evals.benchmark_eval \
  --experiment anime_tok_dict_long --data-root "${DATASET_ROOT}" \
  --checkpoint "${CHECKPOINT}" --codebook-path "${CODEBOOK}" \
  --split valid --modes teacher-forced free-running --max-generation-length 4096 \
  --comparison-manifest "${AUDIT_DIR}/five_bins_manifest.json" \
  --run-name baseline_both --output-dir "${AUDIT_DIR}"

python -m evals.long_sequence_eval \
  --benchmark-report "${AUDIT_DIR}/baseline_both_report.json" \
  --codebook-path "${CODEBOOK}" --output "${AUDIT_DIR}/length_bins.json"
```

Review the saved reconstruction for each populated bin. `insufficient`
means that at least one bin had no observations; `review_required` is not a
visual-quality pass. Keep the parity report and the length-bin report with the
checkpoint used for the run.
