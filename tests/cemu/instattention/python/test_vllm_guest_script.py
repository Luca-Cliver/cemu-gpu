import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch


class VllmGuestScriptTest(unittest.TestCase):
    def test_async_capacity_and_generated_config(self):
        script = Path(__file__).resolve().parents[4] / "femu-scripts/vllm-opt-guest-test.sh"
        source = script.read_text()
        capacity = "export CEMU_VLLM_FDM_META_BYTES=" + source.split(
            "export CEMU_VLLM_FDM_META_BYTES=", 1)[1].split("mkdir -p /root/models", 1)[0]
        configure = source.split('python - "$run" "$ADAPTER" <<\'PY\'\n', 1)[1].split("\nPY", 1)[0]
        configure = configure[configure.index("config.update("):configure.index("load_runtime(Config(**config))")]
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + capacity +
                    '\nprintf "%s %s" "$CEMU_VLLM_FDM_META_BYTES" "$CEMU_VLLM_FDM_DATA_BYTES"'],
                    env=dict(os.environ, CEMU_FDM_IO_MODE=mode), capture_output=True, text=True, check=True)
                meta, data = map(int, result.stdout.split())
                if mode == "sync":
                    self.assertEqual((meta, data), (128 * 1024**2, 8 * 1024**3))
                else:
                    input_bytes = 512 + 2 * 40 * 1041 * 128 * 2
                    self.assertEqual(meta, 256 * 1024**2)
                    self.assertEqual(data, 12 * 1024**3 + (input_bytes + 4095) // 4096 * 4096)
                    self.assertGreater(data - 2 * input_bytes, 2713600 * 4096)
                    self.assertLess(meta + data + 256 * 1024**2, 16 * 1024**3)
                context = dict(config={}, root=Path("/run"), settings=dict(program="/attention.so"), Path=Path)
                with patch.dict(os.environ, CEMU_VLLM_FDM_META_BYTES=str(meta), CEMU_VLLM_FDM_DATA_BYTES=str(data)):
                    exec(configure, dict(os=os), context)
                self.assertEqual((context["config"]["meta_bytes"], context["config"]["data_bytes"]), (meta, data))

    def test_recorder_selection(self):
        script = Path(__file__).resolve().parents[4] / "femu-scripts/vllm-opt-guest-test.sh"
        block = script.read_text().split("record=()", 1)[1].split('"${record[@]}" python', 1)[0]
        for mode in ("sync", "async"):
            for trace in ("0", "1"):
                with self.subTest(mode=mode, trace=trace):
                    result = subprocess.run(["bash", "-c", "set -euo pipefail\nrecord=()\n" + block +
                        '\nprintf "%s\\n" "${#record[@]}" "$profile" "${CEMU_URING_TRACE:-off}"\n' +
                        'if ((${#record[@]})); then printf "%s\\n" "${record[@]}"; fi'],
                        env=dict(os.environ, CEMU_FDM_IO_MODE=mode, trace=trace,
                                 ADAPTER="/adapter", run="/run", CEMU_URING_TRACE="stale"),
                        capture_output=True, text=True, check=True)
                    lines = result.stdout.splitlines()
                    self.assertEqual(lines[1], "detailed" if trace == "1" else "basic")
                    self.assertEqual(lines[2], "/run/uring" if mode == "async" and trace == "1" else "off")
                    if mode == "sync" and trace == "1":
                        self.assertGreater(int(lines[0]), 0)
                        self.assertIn("/adapter/experiments/pwrite_stack_trace.py", lines)
                    else:
                        self.assertEqual(int(lines[0]), 0)


if __name__ == "__main__":
    unittest.main()
