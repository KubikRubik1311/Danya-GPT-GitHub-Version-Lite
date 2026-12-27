import unittest

from train_core import encode_dialogue_corpus, batch, find_answer_spans


class CharacterTokenizer:
    def encode(self, text):
        return [ord(char) for char in text]


class TrainingMaskTests(unittest.TestCase):
    def test_assistant_answers_and_end_markers_receive_loss(self):
        raw = (
            "Пользователь: Вопрос один?\nDanya GPT: Ответ один.\n\n"
            "Пользователь: Вопрос два?\nDanya GPT: Ответ два."
        )
        ids, mask = encode_dialogue_corpus(raw, CharacterTokenizer())
        decoded = "".join(chr(value) for value in ids.tolist())
        self.assertIn("Пользователь: Вопрос один?", decoded)
        self.assertIn("Danya GPT: Ответ один.", decoded)
        self.assertEqual(len(ids), len(mask))
        marked = "".join(
            chr(value) for value, active in zip(ids.tolist(), mask.tolist()) if active
        )
        self.assertEqual(marked, "Ответ один.\n\nОтвет два.\n\n")
        self.assertEqual(float(mask.sum()), len(marked))

    def test_answer_spans_are_detected_separately(self):
        import torch

        mask = torch.zeros(30, dtype=torch.float32)
        mask[4:9] = 1
        mask[15:24] = 1
        self.assertEqual(find_answer_spans(mask), [(4, 9), (15, 24)])

    def test_batch_contains_answer_targets_and_prompt_context(self):
        import random
        import torch

        random.seed(0)
        ids = torch.arange(200, dtype=torch.long)
        mask = torch.zeros(200, dtype=torch.float32)
        mask[60:84] = 1
        x, y, target_mask = batch(ids, mask, 4, 32, "cpu")
        self.assertEqual(tuple(x.shape), (4, 32))
        self.assertEqual(tuple(y.shape), (4, 16))
        self.assertEqual(tuple(target_mask.shape), (4, 16))
        self.assertTrue(bool(target_mask.any()))
        self.assertTrue(bool((target_mask.sum(dim=1) >= 24).all()))
        # The complete short answer is trained while preceding prompt
        # context remains inside each sampled window.
        self.assertTrue(bool((x[:, 0] < 60).all()))
        self.assertTrue(bool((x[:, 0] >= 51).all()))
        self.assertTrue(bool((x[:, 0] <= 55).all()))
        self.assertTrue(bool((y[:, -1] >= 83).all()))


if __name__ == "__main__":
    unittest.main()
