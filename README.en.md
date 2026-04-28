# DeepSeek-V4 Inference Annotated

[简体中文](README.md) | English

[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/main) inference code, reorganized as a standalone annotated version. DeepSeek-V4-Pro is similar.

This repository keeps the original inference implementation close to the source while adding comments and a cleaner standalone structure for study and experimentation.

## Contents

- `inference/`: model definition, weight conversion, CUDA/Torch inference entrypoints, and runtime requirements.
- `encoding/`: DeepSeek-V4 prompt encoding reference implementation and regression tests.

## Usage

See [inference/README.md](inference/README.md) for inference setup, weight conversion, and generation commands.

See [encoding/README.md](encoding/README.md) for the prompt encoding format and usage examples.
