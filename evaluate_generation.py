"""Generate fixed Russian dialogue samples to inspect actual checkpoint quality."""
import argparse
from pathlib import Path

import torch

from danya_core import DanyaGPT, GPTConfig, tokenizer_from_dict


PROMPTS = [
    "Привет!",
    "Привет! Коротко расскажи, что ты умеешь.",
    "Что ты можешь делать?",
    "Умеешь ли ты искать свежую информацию в интернете?",
    "Можешь ли ты помогать с программированием?",
    "Что такое алгоритм?",
    "Для чего нужен GitHub?",
    "Объясни, что такое искусственный интеллект.",
    "Чем отличается файл от папки?",
]


def main():
    parser = argparse.ArgumentParser(description="Проверка реальных ответов Danya GPT")
    parser.add_argument("--model", default="danya_gpt_core.pt")
    parser.add_argument("--out", default="generation_samples.txt")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens должен быть положительным")

    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    model = DanyaGPT(GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    tokenizer = tokenizer_from_dict(checkpoint.get("tokenizer"))

    sections = [
        f"Checkpoint step: {checkpoint.get('step', 'unknown')}",
        f"Architecture: {checkpoint['config']}",
        "Важно: это примеры генерации, а не автоматическая оценка фактической точности.",
    ]
    for prompt in PROMPTS:
        prefix = f"Пользователь: {prompt}\nDanya GPT:"
        input_ids = torch.tensor([tokenizer.encode(prefix)], dtype=torch.long)
        output = model.generate(
            input_ids,
            max_new_tokens=args.tokens,
            temperature=0.7,
            top_k=30,
            top_p=0.9,
            repetition_penalty=1.12,
            repeat_window=64,
        )
        sections.append("\n" + "=" * 60 + f"\nВОПРОС: {prompt}\nОТВЕТ:\n")
        generated = tokenizer.decode(output[0, input_ids.shape[1]:].tolist())
        role_markers = ("\\nПользователь:", "\\nDanya GPT:")
        stop_positions = [generated.find(marker) for marker in role_markers]
        stop_positions = [position for position in stop_positions if position >= 0]
        if stop_positions:
            generated = generated[:min(stop_positions)]
        sections.append(generated.strip() or "[пустой ответ]")

    Path(args.out).write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(Path(args.out).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
