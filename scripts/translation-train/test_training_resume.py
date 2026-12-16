"""CPU regression tests using a tiny random Gemma 4, with no downloaded model."""

import tempfile
import unittest
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

from train_dpo_5090 import seq_logp_and_nll
from train_translator_5090 import completion_loss, restore_training_state, save_training_state


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        config = Gemma4TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=32, global_head_dim=32,
            vocab_size_per_layer_input=128, hidden_size_per_layer_input=16, use_cache=False,
            layer_types=["sliding_attention", "full_attention"], final_logit_softcapping=30.0,
        )
        self.model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=config))
        self.ids = torch.tensor([[2, 32, 75, 34, 101, 1], [2, 24, 93, 65, 1, 0]])
        self.mask = self.ids.ne(0).long()
        self.labels = torch.tensor([[-100, -100, -100, 34, 101, 1], [-100, -100, 93, 65, 1, -100]])

    def test_target_projection_matches_full_loss_and_gradient(self):
        full = self.model(input_ids=self.ids, attention_mask=self.mask, labels=self.labels).loss
        full.backward()
        ref = self.model.lm_head.weight.grad.clone()
        self.model.zero_grad()
        short = completion_loss(self.model, self.ids, self.mask, self.labels)
        short.backward()
        torch.testing.assert_close(short, full)
        torch.testing.assert_close(self.model.lm_head.weight.grad, ref)

    def test_preference_log_prob_matches_full_projection(self):
        labels = self.labels[0:1]
        full = self.model(input_ids=self.ids[0:1], labels=labels).loss
        logp, nll = seq_logp_and_nll(self.model, self.ids[0].tolist(), labels[0].tolist(), torch.device("cpu"))
        torch.testing.assert_close(nll, full)
        torch.testing.assert_close(logp, -full * 3)

    def test_restart_restores_adapter_adam_schedule_dropout_and_best_weights(self):
        model = get_peft_model(self.model, LoraConfig(r=4, lora_dropout=0.2, target_modules=["q_proj"]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

        def step():
            optimizer.zero_grad()
            completion_loss(model, self.ids, self.mask, self.labels).backward()
            optimizer.step()
            scheduler.step()
            return {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}

        best = step()
        history = [{"opt_step": 1, "val_loss": 0.7}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.pt"
            save_training_state(path, {"seed": 1}, model, optimizer, scheduler, 1, history, 1, best)
            expected = step()
            expected_lr = scheduler.get_last_lr()
            step()
            with self.assertRaises(ValueError):
                restore_training_state(path, {"seed": 2}, model, optimizer, scheduler)
            saved = restore_training_state(path, {"seed": 1}, model, optimizer, scheduler)
            self.assertEqual(saved[:3], (1, history, 1))
            torch.testing.assert_close(saved[3], best, rtol=0, atol=0)
            torch.testing.assert_close(step(), expected, rtol=0, atol=0)
            self.assertEqual(scheduler.get_last_lr(), expected_lr)


if __name__ == "__main__":
    unittest.main()
