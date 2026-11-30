"""CPU regression for flat server_info and legacy nested configuration."""

import unittest

from run import validate_server_config


class ServerInfoTest(unittest.TestCase):
    def setUp(self):
        self.config = {"tp_size": 8, "attn_dp_size": 8, "ep_size": 1,
                       "max_running_requests": 32, "speculative_algorithm": None,
                       "disable_radix_cache": False, "moe_a2a_backend": "none"}

    def test_flat_python_endpoint(self):
        info = {**self.config, "version": "test", "internal_states": []}
        self.assertEqual(validate_server_config(info, 1)["tp_size"], 8)

    def test_legacy_nested_configuration(self):
        self.assertEqual(validate_server_config({"server_args": self.config}, 1), self.config)

    def test_incorrect_configuration_is_rejected_in_both_layouts(self):
        for field, value in (("tp_size", 4), ("attn_dp_size", 2), ("ep_size", 8),
                             ("max_running_requests", 4), ("speculative_algorithm", "EAGLE"),
                             ("disable_radix_cache", True), ("moe_a2a_backend", "deepep")):
            config = {**self.config, field: value}
            for info in (config, {"server_args": config}):
                with self.subTest(field=field, nested="server_args" in info), self.assertRaises(ValueError):
                    validate_server_config(info, 1)

    def test_unknown_response_is_rejected(self):
        for info in ({}, {"status": "ok"}, {"server_args": None}, []):
            with self.subTest(info=info), self.assertRaises(ValueError):
                validate_server_config(info, 1)


if __name__ == "__main__":
    unittest.main()
