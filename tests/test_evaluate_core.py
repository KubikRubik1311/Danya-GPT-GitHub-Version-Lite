import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from danya_core import DanyaGPT, GPTConfig
    from evaluate_core import evaluate_text


@unittest.skipIf(torch is None, "PyTorch is required for model evaluation tests")
class EvaluationTests(unittest.TestCase):
    def test_metrics_are_finite_and_count_predicted_tokens(self):
        config = GPTConfig(
            vocab_size=256,
            block_size=8,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0.0,
        )
        model = DanyaGPT(config)
        class ByteTokenizer:
            @staticmethod
            def encode(text):
                return list(text.encode("utf-8"))
        metrics = evaluate_text(model, ByteTokenizer(), "Simple test text.", torch.device("cpu"))
        self.assertEqual(metrics["tokens"], len("Simple test text.".encode("utf-8")))
        self.assertEqual(metrics["predicted_tokens"], metrics["tokens"] - 1)
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertTrue(math.isfinite(metrics["perplexity"]))
        self.assertGreater(metrics["perplexity"], 0)


if __name__ == "__main__":
    unittest.main()
