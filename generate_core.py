"""Generate text with a trained local Danya GPT checkpoint."""
import argparse
from pathlib import Path

import torch

from danya_core import DanyaGPT, GPTConfig, tokenizer_from_dict


def load_checkpoint(path, device):
    # Checkpoints are local files produced by train_core.py and include RNG metadata.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions predating weights_only
        return torch.load(path, map_location=device)


def main():
    p = argparse.ArgumentParser(description="Генерация текста Danya GPT")
    p.add_argument("--model", default="danya_gpt_core.pt")
    p.add_argument("--prompt", default="Привет! ")
    p.add_argument("--tokens", type=int, default=250)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    if args.tokens < 1:
        p.error("--tokens должен быть положительным")
    if args.temperature <= 0:
        p.error("--temperature должен быть больше нуля")
    if args.top_k < 0:
        p.error("--top-k не может быть отрицательным")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA не обнаружена")
    device = torch.device("cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    path = Path(args.model)
    if not path.is_file():
        p.error(f"Не найдена модель {path}. Сначала запусти train_core.py.")
    checkpoint = load_checkpoint(path, device)
    model = DanyaGPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tokenizer = tokenizer_from_dict(checkpoint.get("tokenizer"))
    prompt_ids = tokenizer.encode(args.prompt) or [32]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, max_new_tokens=args.tokens,
        temperature=args.temperature, top_k=args.top_k if args.top_k > 0 else None)
    print(tokenizer.decode(output[0]))


if __name__ == "__main__":
    main()
