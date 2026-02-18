# FLUX2KL LoRA 训练脚本

这个仓库提供了一个可直接运行的 `train_flux2kl_lora.py`，用于训练 **FLUX.2KL 风格模型**的 LoRA 适配器。

## 功能

- 从 Hugging Face Diffusers 格式的 FLUX 模型加载组件。
- 只训练 Transformer 中注入的 LoRA 参数。
- 支持图像-文本对数据集（`image.xxx` + `image.txt`）。
- 支持 `accelerate` 混合精度和梯度累积。
- 支持定期保存 checkpoint 与最终 LoRA 权重。

## 安装依赖

```bash
pip install torch torchvision accelerate diffusers peft transformers pillow tqdm
```

## 数据格式

`train_data_dir` 目录示例：

```text
train_data/
  0001.jpg
  0001.txt
  0002.png
  0002.txt
```

每张图片需有同名 `.txt` 描述文件。

## 运行示例

```bash
python train_flux2kl_lora.py \
  --pretrained_model_name_or_path black-forest-labs/FLUX.1-dev \
  --train_data_dir ./train_data \
  --output_dir ./outputs/flux2kl-lora \
  --train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_train_steps 2000 \
  --learning_rate 1e-4 \
  --checkpointing_steps 500 \
  --center_crop
```

## 主要参数

- `--rank` / `--alpha`: LoRA 秩和缩放。
- `--resolution`: 输入图像分辨率。
- `--mixed_precision`: `no/fp16/bf16`。
- `--caption_ext`: 文本描述文件后缀（默认 `.txt`）。

## 输出

- 中间 checkpoint：`output_dir/checkpoint-<step>/`
- 最终权重：`output_dir/final-lora/`

> 注意：不同 FLUX 版本在 tokenizer、scheduler 或 transformer 输入细节上可能存在差异；如果你的底模是自定义结构，请根据报错提示微调对应输入字段。
