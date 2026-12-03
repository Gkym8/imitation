import unittest

import hydra
import torch
from omegaconf import OmegaConf

import policy_fixture as fixture
from baseline.Fusion.config import configure_fusion
from baseline.longDP.memory_bank import LongDPMemoryBank
from imitation_learning.models.encoders.image_encoders import SharedModelManager
from imitation_learning.utils.config_utils import compose_training_config


class LongDPMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.PolicyFixture.setUpClass()

    def tearDown(self):
        SharedModelManager.reset()

    def test_task_override(self):
        launch = OmegaConf.create({
            "task_name": "put_back_block", "policy_name": "diffusion_memory_transformer",
            "workspace": {"model": {"memory_bank_type": "longDP"}},
        })
        with hydra.initialize_config_dir(config_dir=str(fixture.CONFIG_DIR), version_base=None):
            cfg = compose_training_config(launch)
        model = cfg.workspace.model
        self.assertEqual(model.memory_bank_type, "longDP")
        self.assertEqual(model.execution_chunk_length, 10)
        self.assertEqual(dict(model.memory_eviction), {"keep_first": False, "keep_recent": 0})
        self.assertEqual(model.denoising_network_partial.shadow_horizon, 0)
        self.assertFalse(model.denoising_network_partial.use_conditioned_slot_gate)
        self.assertEqual(cfg.workspace.trainer.gate_selectivity_loss_weight, 0)

    def test_fifo_in_training_and_inference(self):
        self.check_fifo(None)  # Older longDP checkpoints stored null.

    def test_protected_fifo_in_training_and_inference(self):
        self.check_fifo({"keep_first": True, "keep_recent": 1})

    def check_fifo(self, eviction):
        helper = fixture.PolicyFixture()
        cfg = helper.make_config(merge_size=[4, 8])
        cfg.workspace.model.memory_bank_type = "longDP"
        cfg.workspace.model.memory_eviction = eviction
        cfg.workspace.model.denoising_network_partial.max_history_len = 3
        configure_fusion(cfg)
        policy = helper.instantiate_policy(cfg)
        batch = helper.make_batch(anchors=5)
        for start, count in [(0, 3), (3, 2)]:
            chunk = {key: value[:, start:start + count + 1] for key, value in batch.items()}
            chunk.update(_streaming_supervised_length=count, _streaming_reset=start == 0,
                         _streaming_final=start == 3)
            loss = policy.compute_streaming_loss(chunk)
            self.assertEqual(set(loss), {"action"})
            loss["action"].backward()
            end = start + count
            oldest = 0 if eviction else end - 3
            self.assertEqual(policy.latest_training_slot_ids, ((oldest, end - 2, end - 1),))

        policy.eval()
        with torch.inference_mode():
            for anchor in range(5):
                obs = {key: batch[key][:, anchor] for key in ("head_camera_feature", "agent_pos")}
                obs["episode_idx"] = torch.tensor([0])
                policy.predict_action(obs)
                bank = policy.online_memory_banks[0]
                self.assertIsInstance(bank, LongDPMemoryBank)
                expected = list(range(max(0, anchor - 2), anchor + 1))
                if eviction:
                    expected[0] = 0
                self.assertEqual([s.frame_index for s in bank.slots], [10 * i for i in expected])
        policy.reset()
        self.assertFalse(policy.online_memory_banks)
