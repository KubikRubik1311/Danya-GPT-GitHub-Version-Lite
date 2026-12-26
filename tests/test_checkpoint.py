"""Smoke tests for local Transformer checkpoints and training resume."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from bpe_tokenizer import BPETokenizer
    from danya_core import DanyaGPT, GPTConfig, tokenizer_from_dict
    from train_core import load_checkpoint, restore_rng, save_checkpoint


@unittest.skipIf(torch is None, "PyTorch is optional for the lightweight desktop app")
class CheckpointTests(unittest.TestCase):
    def test_checkpoint_restores_model_optimizer_and_bpe(self):
        tokenizer = BPETokenizer.train(
            "Привет мир. Danya GPT учится. " * 8,
            vocab_size=280,
            min_frequency=2,
        )
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=8,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0.0,
        )
        model = DanyaGPT(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        tokens = tokenizer.encode("Привет мир. Danya GPT")
        tokens = (tokens * 4)[:18]
        x = torch.tensor([tokens[:8], tokens[1:9]], dtype=torch.long)
        y = torch.tensor([tokens[1:9], tokens[2:10]], dtype=torch.long)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()

        args = SimpleNamespace(batch_size=2, lr=1e-3, seed=7)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "resume.pt"
            save_checkpoint(
                checkpoint_path, model, optimizer, tokenizer,
                step=17, data_hash="test-corpus-hash", args=args,
            )
            self.assertTrue(checkpoint_path.is_file())

            checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
            self.assertEqual(checkpoint["step"], 17)
            self.assertEqual(checkpoint["data_sha256"], "test-corpus-hash")

            restored_tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
            sample = "Привет, Danya GPT!"
            self.assertEqual(
                restored_tokenizer.decode(restored_tokenizer.encode(sample)),
                sample,
            )

            restored_model = DanyaGPT(GPTConfig(**checkpoint["config"]))
            restored_model.load_state_dict(checkpoint["model_state"])
            restored_optimizer = torch.optim.AdamW(
                restored_model.parameters(), lr=1e-3
            )
            restored_optimizer.load_state_dict(checkpoint["optimizer_state"])
            self.assertTrue(restored_optimizer.state)
            restore_rng(checkpoint)


if __name__ == "__main__":
    unittest.main()
