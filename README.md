# DeepSeek-V4 Flash Inference

This repository contains the standalone inference and prompt encoding code released with DeepSeek-V4.

## Repository Layout

- `inference/`: model definition, weight conversion, CUDA/Torch inference entrypoints, and runtime requirements.
- `encoding/`: DeepSeek-V4 prompt encoding reference implementation and regression tests.

## Quick Start

Install inference dependencies:

```bash
pip install -r inference/requirements.txt
```

Convert Hugging Face checkpoints to the local inference format:

```bash
cd inference
export EXPERTS=256
export MP=4
export CONFIG=config.json
python convert.py \
  --hf-ckpt-path "${HF_CKPT_PATH}" \
  --save-path "${SAVE_PATH}" \
  --n-experts "${EXPERTS}" \
  --model-parallel "${MP}"
```

Run interactive generation:

```bash
torchrun --nproc-per-node "${MP}" generate.py \
  --ckpt-path "${SAVE_PATH}" \
  --config "${CONFIG}" \
  --interactive
```

Run batch generation from a file:

```bash
torchrun --nproc-per-node "${MP}" generate.py \
  --ckpt-path "${SAVE_PATH}" \
  --config "${CONFIG}" \
  --input-file "${FILE}"
```

See [inference/README.md](inference/README.md) and [encoding/README.md](encoding/README.md) for module-specific details.

## Tests

The encoding implementation includes a self-contained regression test suite:

```bash
cd encoding
python test_encoding_dsv4.py
```

## Notes

- Model checkpoints and converted weight files are intentionally ignored by Git.
- The extracted source did not include a repository-level license file. Add the correct upstream license before public redistribution.
