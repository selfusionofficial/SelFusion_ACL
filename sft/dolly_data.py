import json
from pathlib import Path
from typing import Iterable, List

import torch
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, data: List[dict]):
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def _iter_dolly_samples(file_path: Path) -> Iterable[dict]:
    with file_path.open("r") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            data = json.load(f)
            for sample in data:
                yield sample
        else:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def preprocess_dolly(file_path: str, tokenizer, max_length: int = 2048, model_type: str = "llama") -> Dataset:
    """
    Preprocess Dolly dataset with support for different model types.
    
    Args:
        file_path: Path to the Dolly dataset file
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        model_type: Type of model ("llama" or "qwen")
    """
    dataset_path = Path(file_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dolly file not found: {dataset_path}")

    processed = []
    for sample in _iter_dolly_samples(dataset_path):
        instruction = sample.get("instruction", "").strip()
        context = sample.get("context", "") or sample.get("input")
        context = context.strip()

        response = sample.get("response", "") or sample.get("output", "")
        response = response.strip()
        
        if not response or not instruction:
            continue

        # Build Dolly template content (same for both)
        if context:
            dolly_content = (
                "Below is an instruction that describes a task, paired with an input that provides further context. "
                "Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{instruction}\n\n### Input:\n{context}\n\n### Response:\n"
            )
        else:
            dolly_content = (
                "Below is an instruction that describes a task. "
                "Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{instruction}\n\n### Response:\n"
            )

        # Apply format based on model type
        if model_type == "qwen":
            # Wrap Dolly template in Qwen format
            template = f"<|im_start|>user\n{dolly_content}<|im_end|>\n<|im_start|>assistant\n"
            full_text = template + response + "<|im_end|>"
            
            # Tokenize
            template_ids = tokenizer(template, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            full_ids = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            
            prompt_len = template_ids.size(-1)
            total_len = full_ids.size(-1)
            
            if total_len > max_length:
                continue
            
            padding_length = max_length - total_len
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            padding = torch.full((padding_length,), pad_id, dtype=full_ids.dtype)
            padded = torch.cat((full_ids, padding), dim=-1)
            
        else:
            # LLaMA: use Dolly template directly
            template = dolly_content
            full_text = template + response
            
            # Tokenize
            input_ids = tokenizer(template, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            output_ids = tokenizer(response, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            output_ids = torch.cat((output_ids, torch.tensor([tokenizer.eos_token_id])), dim=-1)
            
            prompt_len = input_ids.size(-1)
            total_len = prompt_len + output_ids.size(-1)
            
            if total_len > max_length:
                continue
            
            padding_length = max_length - total_len
            padding = torch.full((padding_length,), tokenizer.eos_token_id, dtype=input_ids.dtype)
            padded = torch.cat((input_ids, output_ids, padding), dim=-1)

        processed.append(
            dict(
                data=padded,
                input_length=torch.tensor(prompt_len),
                length=torch.tensor(total_len),
            )
        )

    return CustomDataset(processed)