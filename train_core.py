"""Train Danya GPT Core from a plain UTF-8 text file."""
import argparse
from pathlib import Path
import random
import json
import torch
from danya_core import DanyaGPT, GPTConfig, BPETokenizer

def batch(data, batch_size, block_size, device):
    if len(data) <= block_size + 1:
        raise ValueError("Слишком мало текста для выбранного block_size")
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)

@torch.no_grad()
def evaluate(model, train, val, args, device):
    model.eval()
    result = {}
    for name, data in (("train", train), ("val", val)):
        losses = []
        for _ in range(8):
            x, y = batch(data, args.batch_size, args.block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        result[name] = sum(losses) / len(losses)
    model.train()
    return result

def main():
    p = argparse.ArgumentParser(description="Обучение собственной модели Danya GPT")
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--out", default="danya_gpt_core.pt")
    p.add_argument("--tokenizer-out", default="data/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.block_size) < 1:
        p.error("steps, batch-size и block-size должны быть положительными")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA не обнаружена")
    device = torch.device("cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = Path(args.data)
    if not source.is_file():
        p.error(f"Нет файла {source}. Создай обучающий корпус в UTF-8.")
    raw = source.read_text(encoding="utf-8")
    tokenizer = BPETokenizer.train(raw, args.vocab_size, args.min_frequency)
    tokenizer_path = Path(args.tokenizer_out)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path.write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    ids = torch.tensor(tokenizer.encode(raw), dtype=torch.long)
    if len(ids) < args.block_size + 20:
        p.error("Мало данных: добавь текст или уменьши --block-size")
    split = min(max(args.block_size + 2, int(len(ids) * 0.9)), len(ids) - 2)
    train, val = ids[:split], ids[split:]
    if len(val) <= args.block_size + 1:
        val = train[-(args.block_size + 2):]
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=args.block_size, n_layer=args.layers,
                    n_head=args.heads, n_embd=args.width)
    cfg.validate()
    model = DanyaGPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    count = sum(param.numel() for param in model.parameters())
    print(f"Устройство: {device}; токенов: {len(ids):,}; параметров: {count:,}")
    model.train()
    for step in range(1, args.steps + 1):
        x, y = batch(train, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, train, val, args, device)
            print(f"Шаг {step}/{args.steps} | train {metrics['train']:.3f} | val {metrics['val']:.3f}")
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config_dict(), "model_state": model.state_dict(),
                "tokenizer": tokenizer.to_dict()}, target)
    print(f"Сохранено: {target.resolve()}")
    print(f"BPE словарь: {tokenizer.vocab_size} токенов; файл: {tokenizer_path.resolve()}")
    print("Качество зависит от объёма и качества обучающего корпуса.")

if __name__ == "__main__":
    main()
