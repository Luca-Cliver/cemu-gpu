import csv
import json
from pathlib import Path
import tempfile
import unittest

from experiments.export_vllm_kv_trace import export


class ExportKvTraceTest(unittest.TestCase):
    def fixture(self, root, asynchronous, sizes):
        stats = dict(completion_policy="consumed" if asynchronous else "received",
                     client_append_commands=1, device_fragment_commands=len(sizes),
                     client_kv_pack_mode="gpu_prefill")
        (root / "result.json").write_text(json.dumps(dict(model_directory="/root/models/OPT-13B",
                                                         drain=[dict(statistics=stats)])))
        coords = dict(session=33, layer=1, batch=3, token_first=0)
        packet = dict(**coords, phase="prefill", packet_id=17, payload_bytes=8192,
                      bytes=8704, success=True, start_ns=100, end_ns=200,
                      completion_boundary="submission" if asynchronous else "write_return")
        (root / "trace").mkdir()
        path = root / ("application-packets.jsonl" if asynchronous else "trace/packets.jsonl")
        path.write_text(json.dumps(packet) + "\n")
        fragments = [dict(**coords, token_count=2, controller=0, generation=1, ns=9000+index,
                          clock="device_virtual_ns", event="received", operation=1, failed=False,
                          command_id=index+5, slot=index, bytes=size+512, payload_bytes=size)
                     for index, size in enumerate(sizes)]
        (root / "fdm-slots.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fragments))

    def test_split_commands_and_return_boundary(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root, asynchronous, [4096, 4096])
                export(root, root / "out")
                self.assertEqual(json.loads((root / "out/manifest.json").read_text())["model"], "OPT-13B")
                with (root / "out/app-append.csv").open() as source:
                    row, = csv.DictReader(source)
                self.assertEqual(row["nvme_fragments"], "2")
                self.assertEqual(row["return_boundary"], "submission" if asynchronous else "write_return")
                with (root / "out/received-fragments.csv").open() as source:
                    fragments = list(csv.DictReader(source))
                self.assertEqual([row["app_packet_id"] for row in fragments], ["17", "17"])
                self.assertEqual([row["device_received_rel_ns"] for row in fragments], ["0", "1"])

    def test_incomplete_payload_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, True, [4096])
            with self.assertRaisesRegex(ValueError, "byte total"):
                export(root, root / "out")
            self.assertFalse((root / "out").exists())
