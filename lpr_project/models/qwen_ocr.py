from __future__ import annotations

import re
from typing import Optional

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)

from lpr_project.config import OCRConfig

class QwenOCRModel:
    def __init__(self, config: OCRConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(
            config.model_name,
            trust_remote_code=config.trust_remote_code,
            use_fast=False,
        )
        model_kwargs = {
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            "device_map": "auto" if self.device == "cuda" else None,
            "trust_remote_code": config.trust_remote_code,
        }
        if self.device == "cuda" and config.use_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForImageTextToText.from_pretrained(
            config.model_name,
            **model_kwargs,
        )
        self.model.eval()

    def predict_text(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        final_prompt = prompt or self.config.prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": final_prompt},
                ],
            }
        ]
        chat_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[chat_prompt],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
            )
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        decoded = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        cleaned = re.sub(r"[^A-Za-z0-9]", "", decoded).upper()
        return cleaned
