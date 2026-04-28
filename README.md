# DeepSeek-V4 Inference Annotated

简体中文 | [English](README.en.md)

[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/main) 推理代码的独立整理与注释版本。DeepSeek-V4-Pro 也类似。

本仓库尽量保持原始推理实现的结构和逻辑，同时补充注释，并整理成更方便学习和实验的独立仓库。

## 内容

- `inference/`：模型定义、权重转换、CUDA/Torch 推理入口和运行依赖。
- `encoding/`：DeepSeek-V4 prompt encoding 参考实现和回归测试。


## 使用

推理部分的安装、权重转换和运行方式见 [inference/README.md](inference/README.md)。

Prompt encoding 的格式说明和使用示例见 [encoding/README.md](encoding/README.md)。
