# SPDX-License-Identifier: MIT
"""Verify Muse-Glimmer-1.5-30B Profile B geometry, 5-bank Direct-RAM limits, and namespace isolation."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import convert_glimmer15 as conv


class Glimmer15ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
        self.dev = json.loads((ROOT / "config/development.json").read_text(encoding="utf-8"))
        self.geom = json.loads((ROOT / "config/glimmer15_geometry.json").read_text(encoding="utf-8"))
        self.lock = json.loads((ROOT / "native/glimmer15/dependencies.lock.json").read_text(encoding="utf-8"))

    def test_no_ci_workflows_exist(self) -> None:
        self.assertFalse((ROOT / ".github/workflows").exists())

    def test_committed_development_policy_remains_fail_closed(self) -> None:
        for flag in (
            "console_operations_enabled",
            "deployment_enabled",
            "console_validation_enabled",
            "validation_deployment_enabled",
        ):
            self.assertIs(self.dev.get(flag), False, f"{flag} must remain False in committed config")

    def test_title_port_and_cache_namespaces_are_isolated(self) -> None:
        self.assertEqual(self.app["title_id"], "PPSA99195")
        self.assertNotIn(self.app["title_id"], ("PPSA99191", "PPSA99194"))
        self.assertEqual(self.app["port"], 8088)
        self.assertNotIn(self.app["port"], (8086, 8087))
        self.assertEqual(self.app["model_id"], "muse-glimmer-1.5-30b")
        self.assertEqual(self.app["profile"], "profile_b_resident")
        self.assertEqual(self.app["context_tokens"], 65536)

        targets = self.geom["ps5_memory_and_cache_targets"]
        self.assertEqual(targets["ssd_prefix_magic"], "MGPXSSD1")
        self.assertEqual(targets["embd_shard_magic"], "MGEMQ801")
        self.assertNotIn(targets["ssd_prefix_magic"], ("QWPXSSD1", "Q4PXSSD1"))
        self.assertEqual(len(targets["ssd_prefix_magic"].encode("ascii")), 8)
        self.assertEqual(len(targets["embd_shard_magic"].encode("ascii")), 8)

        cache_id = self.lock["ps5_vulkan_inference"]["profile_cache_id"]
        self.assertIn("glimmer15", cache_id)
        self.assertNotIn(
            cache_id,
            (
                "cumulative-compute-gl2-cache-fastwait-d60e61b0912be4415c6a2574",
                "ps5-qwen4-cumulative-compute-gl2-cache-fastwait-d60e61b0912be441",
            ),
        )

    def test_driver_and_model_pins_match_locked_provenance(self) -> None:
        drv = self.lock["ps5_vulkan_inference"]
        self.assertEqual(drv["repository"], "akiba-tokyo-jp/PS5-Vulkan-Inference")
        self.assertEqual(drv["revision"], "9c4bcc0e56b4473007485488831e12e3cc5ac7d3")
        self.assertEqual(drv["profile"], "cumulative-compute-gl2-cache-fastwait")
        self.assertIs(drv["persistent_caches_enabled"], False)

        self.assertEqual(self.lock["model"]["repository"], "meta-models/Muse-Glimmer-1.5-30B")
        self.assertEqual(self.lock["model"]["revision"], "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
        self.assertEqual(self.lock["model"]["revision"], self.geom["target"]["revision"])
        self.assertEqual(self.geom["target"]["tokenizer_pre"], "inkling2")

    def test_profile_b_731_tensors_5_banks_and_iswa_kv_pricing(self) -> None:
        t = self.geom["target"]
        pb = self.geom["profile_b_resident"]
        targets = self.geom["ps5_memory_and_cache_targets"]

        self.assertEqual(t["swa_layers"] + t["global_layers"], t["num_hidden_layers"])
        self.assertEqual((t["swa_layers"], t["global_layers"]), (39, 13))
        self.assertEqual((t["hidden_size"], t["intermediate_size"], t["vocab_size"]), (6656, 19968, 202048))

        plan = conv.audit_plan()
        self.assertEqual(plan["tensor_count"], 731)
        self.assertEqual(plan["gpu_resident_tensors"], 730)
        self.assertEqual(plan["ssd_mapped_tensors"], 1)
        self.assertEqual(plan["footprint_profile_b_bytes"]["device_weights"], pb["gpu_resident_bytes"])
        self.assertEqual(plan["footprint_profile_b_bytes"]["device_weights"], 8540197120)
        self.assertEqual(plan["footprint_profile_b_bytes"]["mapped_embeddings"], pb["ssd_token_embd_bytes"])
        self.assertEqual(plan["footprint_profile_b_bytes"]["mapped_embeddings"], 1428883456)
        self.assertEqual(plan["total_profile_b_model_bytes"], 9969080576)
        self.assertLess(pb["gpu_resident_bytes"], targets["admitted_resident_device_ceiling_bytes"])

        self.assertEqual(len(plan["direct_ram_banks"]), 5)
        for bank in plan["direct_ram_banks"]:
            self.assertLessEqual(bank["bytes"], conv.PS5_VULKAN_MAX_BANK_BYTES)
            self.assertLess(bank["bytes"], 2 * 1024 * 1024 * 1024)

        self.assertEqual(plan["iswa_q8_0_kv_pricing"]["ctx_32768"]["total_kv_bytes"], targets["kv_q8_0_32k_total_bytes"])
        self.assertEqual(plan["iswa_q8_0_kv_pricing"]["ctx_64k" if "ctx_64k" in plan["iswa_q8_0_kv_pricing"] else "ctx_65536"]["total_kv_bytes"], targets["kv_q8_0_64k_total_bytes"])

        self.assertGreaterEqual(targets["os_direct_reserve_floor_mib"], 1024)
        self.assertGreaterEqual(targets["os_flexible_reserve_floor_mib"], 264)


if __name__ == "__main__":
    unittest.main()
