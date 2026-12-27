"""Train or resume the Danya GPT Core Transformer."""
import argparse
import hashlib
import math
import json
import os
from pathlib import Path
import random
import tempfile
import warnings

import torch
from danya_core import DanyaGPT, GPTConfig, tokenizer_from_dict, BPETokenizer


def encode_dialogue_corpus(raw, tokenizer):
    """Encode dialogue turns and train the loss only on assistant answer tokens."""
    import re

    token_ids = []
    loss_mask = []
    paragraphs = re.split(r"\n\s*\n+", raw)
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        match = re.search(r"(?m)^Danya GPT:\s*", paragraph)
        if not match:
            continue
        prompt_ids = tokenizer.encode(paragraph[:match.end()])
        answer = paragraph[match.end():].strip()
        if not answer:
            continue
        answer_ids = tokenizer.encode(answer)
        separator_ids = tokenizer.encode("\n\n")
        token_ids.extend(prompt_ids)
        loss_mask.extend([0.0] * len(prompt_ids))
        token_ids.extend(answer_ids)
        loss_mask.extend([1.0] * len(answer_ids))
        token_ids.extend(separator_ids)
        loss_mask.extend([1.0] * len(separator_ids))

    if not token_ids:
        raise ValueError("В корпусе не найдено диалогов с непустыми строками Danya GPT:")
    if not any(loss_mask):
        raise ValueError("В корпусе нет токенов ответов для обучения.")
    return torch.tensor(token_ids, dtype=torch.long), torch.tensor(loss_mask, dtype=torch.float32)


def find_answer_spans(loss_mask):
    """Return half-open ranges for each assistant answer in the flattened corpus."""
    active = loss_mask.to(dtype=torch.bool).tolist()
    spans = []
    start = None
    for index, is_answer in enumerate(active + [False]):
        if is_answer and start is None:
            start = index
        elif not is_answer and start is not None:
            spans.append((start, index))
            start = None
    return spans


def batch(data, loss_mask, batch_size, block_size, device, spans=None):
    if len(data) <= block_size + 1:
        raise ValueError("Слишком мало текста для выбранного block_size")
    if spans is None:
        spans = find_answer_spans(loss_mask)
    if not spans:
        raise ValueError("В корпусе нет фрагментов ответов для обучения")

    rows_x, rows_y, rows_mask = [], [], []
    max_start = len(data) - block_size - 1
    for _ in range(batch_size):
        answer_start, answer_end = random.choice(spans)
        answer_length = answer_end - answer_start
        # Train on a substantial part of each answer, not merely its first
        # eight tokens. For short answers this covers the whole answer.
        min_targets = min(max(24, block_size // 2), answer_length, block_size)

        # Half the windows begin at the answer so the model learns to respond
        # directly to the user prompt. The other half sample a later answer
        # segment, teaching it to continue complete responses as well.
        latest_target_start = max(answer_start, answer_end - min_targets)
        if latest_target_start > answer_start and random.random() >= 0.5:
            target_start = random.randint(answer_start, latest_target_start)
        else:
            target_start = answer_start

        earliest = max(0, target_start + min_targets - block_size - 1)
        latest = min(target_start - 1, max_start)
        if latest < earliest:
            start = random.randrange(0, max_start + 1)
        else:
            context_jitter = max(1, block_size // 8)
            start = random.randint(earliest, min(latest, earliest + context_jitter))

        rows_x.append(data[start:start + block_size])
        rows_y.append(data[start + 1:start + block_size + 1])
        rows_mask.append(loss_mask[start + 1:start + block_size + 1])

    return (
        torch.stack(rows_x).to(device),
        torch.stack(rows_y).to(device),
        torch.stack(rows_mask).to(device),
    )

@torch.no_grad()
def evaluate(model, train, train_mask, val, val_mask, batch_size, block_size, device,
             train_spans=None, val_spans=None):
    model.eval()
    result = {}
    for name, data, mask, spans in (
        ("train", train, train_mask, train_spans),
        ("val", val, val_mask, val_spans),
    ):
        losses = []
        for _ in range(8):
            x, y, target_mask = batch(
                data, mask, batch_size, block_size, device, spans=spans
            )
            _, loss = model(x, y, loss_mask=target_mask)
            losses.append(loss.item())
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def atomic_save(payload, target):
    """Write a checkpoint beside the destination, then replace it atomically."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=target.name + ".", suffix=".tmp",
            dir=target.parent, delete=False
        ) as temp_file:
            temp_name = temp_file.name
        torch.save(payload, temp_name)
        os.replace(temp_name, target)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.remove(temp_name)


def load_checkpoint(path, device):
    # Checkpoints are local files created by this training script.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions predating weights_only
        return torch.load(path, map_location=device)


def save_checkpoint(path, model, optimizer, tokenizer, step, data_hash, args):
    payload = {
        "format_version": 2,
        "step": step,
        "config": model.config_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "data_sha256": data_hash,
        "training": {
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
            "gradient_accumulation": getattr(args, "gradient_accumulation", 1),
            "warmup_steps": getattr(args, "warmup_steps", 100),
            "min_lr_ratio": getattr(args, "min_lr_ratio", 0.1),
        },
        "rng_state": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    atomic_save(payload, path)


def restore_rng(checkpoint):
    state = checkpoint.get("rng_state") or {}
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    cuda_state = state.get("cuda")
    if cuda_state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([item.cpu() for item in cuda_state])
        except (RuntimeError, ValueError):
            warnings.warn("Не удалось восстановить CUDA RNG; продолжение будет не полностью воспроизводимым.")


def main():
    p = argparse.ArgumentParser(description="Обучение собственной модели Danya GPT")
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--out", default="danya_gpt_core.pt")
    p.add_argument("--tokenizer-out", default="data/tokenizer.json")
    p.add_argument("--resume", help="Путь к checkpoint для продолжения обучения")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--steps", type=int, default=2000,
                   help="Количество новых шагов обучения (при --resume добавляются к сохранённому шагу)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gradient-accumulation", type=int, default=1,
                   help="Число micro-batch на один шаг оптимизатора")
    p.add_argument("--warmup-steps", type=int, default=100,
                   help="Плавный разгон learning rate в начале обучения")
    p.add_argument("--min-lr-ratio", type=float, default=0.1,
                   help="Минимальный LR как доля от --lr в конце cosine decay")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--checkpoint-every", type=int, default=200,
                   help="Сохранять checkpoint каждые N шагов")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()

    if min(args.steps, args.batch_size, args.eval_every, args.checkpoint_every) < 1:
        p.error("steps, batch-size, eval-every и checkpoint-every должны быть положительными")
    for name in ("block_size", "layers", "heads", "width"):
        value = getattr(args, name)
        if value is not None and value < 1:
            p.error(f"--{name.replace(chr(95), chr(45))} должен быть положительным")
    if args.lr <= 0:
        p.error("--lr должен быть больше нуля")
    if args.gradient_accumulation < 1:
        p.error("--gradient-accumulation должен быть не меньше 1")
    if args.warmup_steps < 0:
        p.error("--warmup-steps не может быть отрицательным")
    if not 0 < args.min_lr_ratio <= 1:
        p.error("--min-lr-ratio должен быть в диапазоне (0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA не обнаружена")

    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    source = Path(args.data)
    if not source.is_file():
        p.error(f"Нет файла {source}. Создай обучающий корпус в UTF-8.")
    raw = source.read_text(encoding="utf-8")
    data_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    checkpoint = None
    start_step = 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            p.error(f"Checkpoint не найден: {resume_path}")
        checkpoint = load_checkpoint(resume_path, device)
        if "config" not in checkpoint or "model_state" not in checkpoint or "tokenizer" not in checkpoint:
            p.error("В checkpoint отсутствуют config, model_state или tokenizer.")
        saved_hash = checkpoint.get("data_sha256")
        if saved_hash and saved_hash != data_hash:
            p.error("Обучающий файл отличается от файла в checkpoint. Для безопасного resume используй тот же data/train.txt.")
        if not saved_hash:
            warnings.warn("В старом checkpoint нет отпечатка корпуса; совпадение данных проверить нельзя.")
        tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
        cfg = GPTConfig(**checkpoint["config"])
        cfg.validate()
        if args.block_size is not None and args.block_size != cfg.block_size:
            p.error(f"block_size в checkpoint равен {cfg.block_size}; нельзя продолжить с --block-size {args.block_size}.")
        model = DanyaGPT(cfg).to(device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        else:
            warnings.warn("В checkpoint нет состояния оптимизатора: веса загружены, но состояние AdamW начнётся заново.")
        start_step = int(checkpoint.get("step", 0))
        restore_rng(checkpoint)
        print(f"Продолжение с шага {start_step}; архитектура и BPE загружены из {resume_path}.")
    else:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        tokenizer = BPETokenizer.train(raw, args.vocab_size, args.min_frequency)
        cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size, block_size=args.block_size or 128,
            n_layer=args.layers or 2, n_head=args.heads or 4, n_embd=args.width or 64
        )
        cfg.validate()
        model = DanyaGPT(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        tokenizer_path = Path(args.tokenizer_out)
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer_path.write_text(
            json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        print(f"BPE словарь сохранён: {tokenizer_path.resolve()}")

    try:
        ids, token_loss_mask = encode_dialogue_corpus(raw, tokenizer)
    except ValueError as error:
        p.error(str(error))
    if len(ids) < cfg.block_size + 20:
        p.error("Мало данных: добавь текст или уменьши --block-size")
    split = min(max(cfg.block_size + 2, int(len(ids) * 0.9)), len(ids) - 2)
    train, val = ids[:split], ids[split:]
    train_mask, val_mask = token_loss_mask[:split], token_loss_mask[split:]
    if len(val) <= cfg.block_size + 1 or not bool(val_mask.any()):
        p.error("В проверочной части недостаточно токенов ответов; увеличь корпус или измени split.")
    train_spans = find_answer_spans(train_mask)
    val_spans = find_answer_spans(val_mask)
    if not train_spans or not val_spans:
        p.error("Не удалось найти границы ответов в train или validation.")

    count = sum(param.numel() for param in model.parameters())
    target = Path(args.out)
    total_step = start_step + args.steps
    print(f"Устройство: {device}; токенов: {len(ids):,}; токенов ответов: {int(token_loss_mask.sum().item()):,}; параметров: {count:,}")
    print(f"План: шаги {start_step + 1}–{total_step} ({args.steps} новых шагов)")
    model.train()

    print(f"Эффективный batch: {args.batch_size * args.gradient_accumulation}; "
          f"warmup: {args.warmup_steps} шагов; cosine decay до {args.min_lr_ratio:.0%} LR.")
    for step in range(start_step + 1, total_step + 1):
        # Linear warmup, затем cosine decay на протяжении текущего запуска.
        local_step = step - start_step
        warmup = min(args.warmup_steps, args.steps)
        if warmup and local_step <= warmup:
            lr_scale = local_step / warmup
        else:
            decay_span = max(1, args.steps - warmup)
            progress = min(1.0, max(0.0, (local_step - warmup) / decay_span))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr_scale = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine
        current_lr = args.lr * lr_scale
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(args.gradient_accumulation):
            x, y, target_mask = batch(
                train, train_mask, args.batch_size, cfg.block_size, device,
                spans=train_spans
            )
            _, loss = model(x, y, loss_mask=target_mask)
            (loss / args.gradient_accumulation).backward()
            accumulated_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        should_eval = step == start_step + 1 or step % args.eval_every == 0 or step == total_step
        should_save = step % args.checkpoint_every == 0 or step == total_step
        if should_eval:
            metrics = evaluate(
                model, train, train_mask, val, val_mask, args.batch_size,
                cfg.block_size, device, train_spans=train_spans, val_spans=val_spans
            )
            mean_loss = accumulated_loss / args.gradient_accumulation
            print(f"Шаг {step}/{total_step} | batch loss {mean_loss:.3f} | "
                  f"train {metrics['train']:.3f} | val {metrics['val']:.3f} | LR {current_lr:.2e}")
        if should_save:
            save_checkpoint(target, model, optimizer, tokenizer, step, data_hash, args)
            print(f"Checkpoint сохранён: {target.resolve()} (шаг {step})")

    print("Обучение завершено. Для продолжения запусти скрипт с --resume.")
    print("Качество зависит от объёма и качества обучающего корпуса.")


if __name__ == "__main__":
    main()
