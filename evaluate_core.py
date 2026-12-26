"""Evaluate a trained Danya GPT checkpoint on a separate UTF-8 text file."""
import argparse
import math
from pathlib import Path

import torch

from danya_core import DanyaGPT, GPTConfig, tokenizer_from_dict


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def evaluate_text(model, tokenizer, text, device):
    token_ids = tokenizer.encode(text)
    block_size = model.config.block_size
    if len(token_ids) < 2:
        raise ValueError("В проверочном файле слишком мало текста.")
    total_loss = 0.0
    predicted_tokens = 0
    model.eval()
    for start in range(0, len(token_ids) - 1, block_size):
        window = token_ids[start:start + block_size + 1]
        if len(window) < 2:
            continue
        x = torch.tensor([window[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([window[1:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        loss_sum = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss_sum.item())
        predicted_tokens += y.numel()
    average_loss = total_loss / predicted_tokens
    perplexity = math.exp(min(average_loss, 80.0))
    return {
        "tokens": len(token_ids),
        "predicted_tokens": predicted_tokens,
        "loss": average_loss,
        "perplexity": perplexity,
    }


def main():
    parser = argparse.ArgumentParser(description="Оценка Danya GPT на отдельном наборе")
    parser.add_argument("--model", default="danya_gpt_core.pt")
    parser.add_argument("--data", required=True, help="Отдельный validation/test UTF-8 файл")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA не обнаружена")
    device = torch.device("cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    model_path, data_path = Path(args.model), Path(args.data)
    if not model_path.is_file():
        parser.error(f"Checkpoint не найден: {model_path}")
    if not data_path.is_file():
        parser.error(f"Проверочный файл не найден: {data_path}")

    checkpoint = load_checkpoint(model_path, device)
    model = DanyaGPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    tokenizer = tokenizer_from_dict(checkpoint.get("tokenizer"))
    text = data_path.read_text(encoding="utf-8")
    try:
        metrics = evaluate_text(model, tokenizer, text, device)
    except ValueError as error:
        parser.error(str(error))

    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Evaluation file: {data_path}")
    print(f"Tokens: {metrics['tokens']}")
    print(f"Cross-entropy loss: {metrics['loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.3f}")
    print("Метрики сравнивай между версиями на одном и том же наборе.")
    print("Низкая loss не гарантирует точные факты или хорошие диалоговые ответы.")


if __name__ == "__main__":
    main()
