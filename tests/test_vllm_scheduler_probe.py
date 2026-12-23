from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

from eval.vllm_scheduler_probe import (
    apply_probe,
    revert_probe,
)


class VLLMSchedulerProbeTest(unittest.TestCase):
    def test_probe_wraps_schedule_and_flushes_without_cprofile_overhead(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            flag_path = Path(directory) / "cprofile.flag"
            out_dir = Path(directory) / "out"
            scheduler_file = Path(directory) / "scheduler.py"
            source = (
                "class Scheduler:\n"
                "    def schedule(self):\n"
                "        KVCacheManager().allocate_slots()\n"
                "        return 'ok'\n"
                "    def update_from_output(self, a, b):\n"
                "        return {}\n"
            )
            scheduler_file.write_text(source, encoding="utf-8")
            apply_probe(scheduler_file)
            self.assertIn("# INFERPROOF_SCHEDULER_PROBE_V1", scheduler_file.read_text())
            revert_probe(scheduler_file)
            self.assertEqual(scheduler_file.read_text(encoding="utf-8"), source)
            apply_probe(scheduler_file)

            sched_mod = types.ModuleType("vllm.v1.core.sched.scheduler")
            kcm_mod = types.ModuleType("vllm.v1.core.kv_cache_manager")

            class KVCacheManager:
                def allocate_slots(self):
                    return None

                def get_computed_blocks(self):
                    return None

            kcm_mod.KVCacheManager = KVCacheManager
            modules = {
                "vllm": types.ModuleType("vllm"),
                "vllm.v1": types.ModuleType("vllm.v1"),
                "vllm.v1.core": types.ModuleType("vllm.v1.core"),
                "vllm.v1.core.sched": types.ModuleType("vllm.v1.core.sched"),
                "vllm.v1.core.sched.scheduler": sched_mod,
                "vllm.v1.core.kv_cache_manager": kcm_mod,
            }
            saved_modules = {key: sys.modules.get(key) for key in modules}
            saved_env = {
                key: os.environ.get(key)
                for key in (
                    "INFERPROOF_SCHED_PROBE",
                    "INFERPROOF_SCHED_PROBE_DIR",
                    "INFERPROOF_SCHED_CPROFILE",
                    "INFERPROOF_SCHED_CPROFILE_FLAG",
                )
            }
            try:
                sys.modules.update(modules)
                sched_mod.KVCacheManager = kcm_mod.KVCacheManager
                os.environ["INFERPROOF_SCHED_PROBE"] = "1"
                os.environ["INFERPROOF_SCHED_PROBE_DIR"] = str(out_dir)
                os.environ.pop("INFERPROOF_SCHED_CPROFILE", None)
                os.environ["INFERPROOF_SCHED_CPROFILE_FLAG"] = str(flag_path)
                exec(  # noqa: S102 - executing generated local probe fixture
                    scheduler_file.read_text(encoding="utf-8"),
                    sched_mod.__dict__,
                )

                instance = sched_mod.Scheduler()
                self.assertEqual(instance.schedule(), "ok")
                flag_path.write_text("on", encoding="utf-8")
                for _ in range(5):
                    instance.schedule()
                flag_path.unlink()
                for _ in range(31):
                    instance.schedule()

                files = list(out_dir.glob("scheduler-*.json"))
                self.assertEqual(len(files), 1)
                summary = json.loads(files[0].read_text(encoding="utf-8"))
                self.assertEqual(summary["schedule_calls"], 32)
                self.assertGreater(
                    summary["method_totals_ms"]["allocate_slots_calls"], 0
                )
                prof_files = list(out_dir.glob("cprofile-window-*.json"))
                self.assertEqual(len(prof_files), 1)
            finally:
                for key, value in saved_modules.items():
                    if value is None:
                        sys.modules.pop(key, None)
                    else:
                        sys.modules[key] = value
                for key, value in saved_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
