#!/usr/bin/env python3
"""Train a LoRA adapter for a FLUX-style diffusion transformer.

This script targets a FLUX.2KL-like checkpoint structure from Hugging Face Diffusers.
It fine-tunes only LoRA layers injected into the transformer module.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, DDPMScheduler, FluxPipeline, FluxTransformer2DModel
from peft import LoraConfig

LOGGER = logging.getLogger("flux2kl_lora")


@dataclass
class TrainConfig:
    pretrained_model_name_or_path: str
    train_data_dir: str
    output_dir: str
    caption_ext: str = ".txt"
    resolution: int = 1024
    center_crop: bool = True
    random_flip: bool = False
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    max_train_steps: int = 2000
    checkpointing_steps: int = 500
    seed: int | None = 42
    num_workers: int = 4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 100
    rank: int = 16
    alpha: int = 16
    dropout: float = 0.0
    mixed_precision: str = "bf16"


class CaptionImageDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        resolution: int,
        caption_ext: str = ".txt",
        center_crop: bool = True,
        random_flip: bool = False,
    ) -> None:
        self.root = Path(root_dir)
        self.caption_ext = caption_ext
        self.samples: list[tuple[Path, Path]] = []

        image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
        for path in sorted(self.root.iterdir()):
            if path.suffix.lower() not in image_extensions:
                continue
            caption = path.with_suffix(caption_ext)
            if caption.exists():
                self.samples.append((path, caption))

        if not self.samples:
            raise ValueError(f"No image/caption pairs found in {root_dir}")

        crop_t = transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution)
        transform_list: list[transforms.Compose | transforms.Normalize | transforms.ToTensor] = [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            crop_t,
        ]
        if random_flip:
            transform_list.append(transforms.RandomHorizontalFlip())
        transform_list.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        self.transform = transforms.Compose(transform_list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, str | torch.Tensor]:
        image_path, caption_path = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.transform(image)
        text = caption_path.read_text(encoding="utf-8").strip()
        return {"pixel_values": pixel_values, "text": text}


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train FLUX.2KL LoRA")
    parser.add_argument("--pretrained_model_name_or_path", required=True)
    parser.add_argument("--train_data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--caption_ext", default=".txt")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true")
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_train_steps", type=int, default=2000)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")

    args = parser.parse_args()
    return TrainConfig(
        pretrained_model_name_or_path=args.pretrained_model_name_or_path,
        train_data_dir=args.train_data_dir,
        output_dir=args.output_dir,
        caption_ext=args.caption_ext,
        resolution=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
        train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_train_steps=args.max_train_steps,
        checkpointing_steps=args.checkpointing_steps,
        seed=args.seed,
        num_workers=args.num_workers,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        mixed_precision=args.mixed_precision,
    )


def collate_fn(examples: Iterable[dict[str, str | torch.Tensor]]) -> dict[str, torch.Tensor | list[str]]:
    examples = list(examples)
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    texts = [str(example["text"]) for example in examples]
    return {"pixel_values": pixel_values, "texts": texts}


def build_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    config = parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )

    project_config = ProjectConfiguration(project_dir=config.output_dir, logging_dir=os.path.join(config.output_dir, "logs"))
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        project_config=project_config,
    )

    if config.seed is not None:
        set_seed(config.seed)

    os.makedirs(config.output_dir, exist_ok=True)

    LOGGER.info("Loading pipeline components from %s", config.pretrained_model_name_or_path)
    pipe = FluxPipeline.from_pretrained(config.pretrained_model_name_or_path, torch_dtype=torch.float32)

    transformer: FluxTransformer2DModel = pipe.transformer
    vae: AutoencoderKL = pipe.vae
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    text_encoder_2 = pipe.text_encoder_2
    tokenizer_2 = pipe.tokenizer_2

    transformer.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)

    lora_config = LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    transformer.add_adapter(lora_config)

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate)

    dataset = CaptionImageDataset(
        root_dir=config.train_data_dir,
        resolution=config.resolution,
        caption_ext=config.caption_ext,
        center_crop=config.center_crop,
        random_flip=config.random_flip,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
    )

    lr_scheduler = build_scheduler(optimizer, config.lr_warmup_steps, config.max_train_steps)

    transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, dataloader, lr_scheduler
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    text_encoder_2.to(accelerator.device, dtype=weight_dtype)

    progress_bar = tqdm(range(config.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Training")

    global_step = 0
    while global_step < config.max_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(transformer):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
                texts = batch["texts"]

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor

                    text_inputs = tokenizer(
                        texts,
                        padding="max_length",
                        max_length=tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    ).to(accelerator.device)
                    text_embeds = text_encoder(text_inputs.input_ids)[0]

                    text_inputs_2 = tokenizer_2(
                        texts,
                        padding="max_length",
                        max_length=tokenizer_2.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    ).to(accelerator.device)
                    pooled_text_embeds = text_encoder_2(text_inputs_2.input_ids)[0]

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                model_pred = transformer(
                    hidden_states=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=text_embeds,
                    pooled_projections=pooled_text_embeds.mean(dim=1),
                    return_dict=False,
                )[0]

                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss.detach().item(), lr=lr_scheduler.get_last_lr()[0])

                if global_step % config.checkpointing_steps == 0 and accelerator.is_main_process:
                    ckpt_dir = Path(config.output_dir) / f"checkpoint-{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(transformer)
                    unwrapped.save_pretrained(ckpt_dir)
                    LOGGER.info("Saved checkpoint to %s", ckpt_dir)

            if global_step >= config.max_train_steps:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = Path(config.output_dir) / "final-lora"
        final_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(transformer)
        unwrapped.save_pretrained(final_dir)
        LOGGER.info("Training complete. LoRA weights saved in %s", final_dir)


if __name__ == "__main__":
    main()
