"""Проверки выбора параметров для явно заданного устройства."""

import unittest
from unittest.mock import patch

from device_utils import default_num_envs, rslrl_brax_wrapper_jax_device_rank


class DeviceSelectionTests(unittest.TestCase):
    def test_cuda_device_rank(self):
        self.assertEqual(rslrl_brax_wrapper_jax_device_rank("cuda"), 0)
        self.assertEqual(rslrl_brax_wrapper_jax_device_rank("cuda:2"), 2)
        self.assertIsNone(rslrl_brax_wrapper_jax_device_rank("cpu"))
        self.assertIsNone(rslrl_brax_wrapper_jax_device_rank("mps"))

    def test_environment_count_uses_selected_device(self):
        self.assertEqual(default_num_envs(device="cuda"), 4096)
        self.assertEqual(default_num_envs(device="cuda:1"), 4096)
        self.assertEqual(default_num_envs(device="cpu"), 64)
        self.assertEqual(default_num_envs(128, device="cuda"), 128)
        with patch("device_utils.default_torch_device", return_value="cpu"):
            self.assertEqual(default_num_envs(), 64)


if __name__ == "__main__":
    unittest.main()
