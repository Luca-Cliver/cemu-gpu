import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from compare_decode_exec_arrival import submission_times, submit_bounds


class DecodeSubmissionTest(unittest.TestCase):
    def test_local_offset_and_arbitrary_epochs(self):
        for epoch in (0, 90_000_000):
            intervals = [(110 + epoch, 225 + epoch, 25, 115),
                         (160 + epoch, 245 + epoch, 60, 142)]
            self.assertEqual(submit_bounds(intervals), [(15, 18), (0, 3)])

    def test_inconsistent_clocks(self):
        with self.assertRaisesRegex(ValueError, "No causal offset"):
            submit_bounds([(110, 221, 20, 120), (160, 170, 60, 100)])

    def test_joins_app_packet_with_uring_request_not_cqe_order(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "run.log").write_text("[vllm-clock] final=hpet\n")
            (folder / "uring.42.jsonl").touch()
            packet = dict(phase="decode", start_ns=105, end_ns=145, layer=0, token_first=1024,
                          success=True, completion_boundary="submission", session=7, packet_id=413, bytes=512)
            (folder / "application-packets.jsonl").write_text(json.dumps(packet))
            write = dict(operation="write", pid=42, exception=False, bytes=512, status=512,
                         payload_kind="kv_append", session=7, packet_id=413,
                         submit_begin_ns=110, submit_end_ns=135, cqe_ns=225)
            execute = dict(operation="execute", pid=42, exception=False, status=0, submit_begin_ns=160, cqe_ns=245)
            key = (0, 1024)
            with patch("compare_decode_exec_arrival.load", return_value=[execute, write]):
                times = submission_times(folder, {key: (25, 115, 60, 142, 0, 7)})
            self.assertEqual(times[key], [(15, 18), (0, 3)])
