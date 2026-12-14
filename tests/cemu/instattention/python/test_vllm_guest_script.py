import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


class VllmGuestScriptTest(unittest.TestCase):
    def test_raise_backing_queue_only_and_restore(self):
        helper = Path(__file__).resolve().parents[4] / "femu-scripts/fdm-fragment-queue.sh"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for nsid in (1, 2):
                namespace = root / f"nvme0c0n{nsid}"
                queue = namespace / "queue"
                queue.mkdir(parents=True)
                (namespace / "nsid").write_text(str(nsid))
                for name, value in (("max_sectors_kb", "1280"), ("max_hw_sectors_kb", "8192"),
                                    ("max_segments", "127")):
                    (queue / name).write_text(value)
            limit = root / "nvme0c0n1/queue/max_sectors_kb"
            settings = root / "settings"
            for initial, target, exit_code in ((1280, 4100, 0), (1280, 4100, 23),
                                               (8192, 4100, 0), (1280, 8193, 1)):
                with self.subTest(initial=initial, target=target, exit_code=exit_code):
                    limit.write_text(str(initial))
                    settings.write_text("")
                    result = subprocess.run(["bash", "-c", '''
set -euo pipefail
source "$1"
fdm_raise_fragment_queue "$2" "$3" "$4"
[[ $(<"$2/nvme0c0n2/queue/max_sectors_kb") == 1280 ]]
exit "$5"
''', "_", helper, root, str(target * 1024), settings, str(exit_code)],
                        capture_output=True, text=True)
                    self.assertEqual(result.returncode, exit_code, result.stderr)
                    self.assertEqual(int(limit.read_text()), initial)
                    if target <= 8192:
                        self.assertIn(f"fdm_queue_effective_kib={max(initial, target)}\n",
                                      settings.read_text())
                    else:
                        self.assertIn("hardware limit", result.stderr)

    def test_fragment_capacity_and_generated_config(self):
        script = Path(__file__).resolve().parents[4] / "femu-scripts/vllm-opt-guest-test.sh"
        source = script.read_text()
        settings = source.split("if (( $# > 1 ));", 1)[0]
        capacity = "export CEMU_VLLM_FDM_META_BYTES=" + source.split(
            "export CEMU_VLLM_FDM_META_BYTES=", 1)[1].split("mkdir -p /root/models", 1)[0]
        configure = source.split('python - "$run" "$ADAPTER" "$prompt_length" <<\'PY\'\n', 1)[1].split("\nPY", 1)[0]
        configure = configure[configure.index("batch = int(os.environ["):configure.index("load_runtime(Config(**config))")]
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                environment = {name: value for name, value in os.environ.items()
                               if not name.startswith("CEMU_")}
                result = subprocess.run(["bash", "-c", settings + capacity +
                    '\nprintf "%s %s" "$CEMU_VLLM_FDM_META_BYTES" "$CEMU_VLLM_FDM_DATA_BYTES"'],
                    env=dict(environment, CEMU_FDM_IO_MODE=mode), capture_output=True, text=True, check=True)
                meta, data = map(int, result.stdout.split())
                slot_bytes = 1310720
                self.assertEqual(meta, 256 * 1024**2)
                self.assertEqual(data, 12 * 1024**3 + slot_bytes)
                self.assertGreater(data - 2 * slot_bytes, 2713600 * 4096)
                self.assertLess(meta + data + 256 * 1024**2, 16 * 1024**3)
                for batch, length in ((8, 256), (8, 1024), (8, 2048), (16, 1024), (32, 512)):
                    context = dict(config={}, root=Path("/run"), settings=dict(program="/attention.so"),
                                   Path=Path, prompt_length=length)
                    with patch.dict(os.environ, CEMU_VLLM_RUN_BATCH=str(batch),
                                    CEMU_VLLM_FDM_META_BYTES=str(meta), CEMU_VLLM_FDM_DATA_BYTES=str(data)):
                        exec(configure, dict(os=os), context)
                    self.assertEqual(context["config"]["request_capacity"], batch)
                    self.assertEqual(context["config"]["fixed_batch_size"], batch)
                    self.assertEqual((context["config"]["meta_bytes"], context["config"]["data_bytes"]), (meta, data))
                    self.assertEqual(context["config"]["max_tokens"], length + 17)

    def test_recorder_selection(self):
        script = Path(__file__).resolve().parents[4] / "femu-scripts/vllm-opt-guest-test.sh"
        block = script.read_text().split("record=()", 1)[1].split("\nkv_round_begin\n", 1)[0]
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
