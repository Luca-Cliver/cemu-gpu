import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


PATH = Path(__file__).resolve().parents[1] / "experiments/analyze_fdm_fragments.py"
SPEC = importlib.util.spec_from_file_location("fragment_trace", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FragmentTraceTest(unittest.TestCase):
    def rows(self, policy=1):
        events = dict(queued=1, granted=2, received=3, ready=4, consume_begin=5,
                      consumed=9, completed=3 if policy == 1 else 10)
        return [dict(version=2, protocol="fragment", clock="device_virtual_ns", controller=0,
                     session=1, generation=1, transfer_id=1, slots=2, slot=0,
                     completion_policy=policy, event=event, ns=stamp, bytes=4608, payload_bytes=4096, operation=1)
                for event, stamp in events.items()]

    def analyze(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace"
            path.write_text("\n".join(map(json.dumps, rows)))
            return MODULE.analyze(path)

    def test_received_and_consumed_completion(self):
        for policy in (1, 2):
            report = self.analyze(self.rows(policy))
            self.assertFalse(report["issues"])
            self.assertEqual(report["append_commands"], 1)
            self.assertEqual(report["size_histogram"][0]["KiB"], 4.5)
            self.assertEqual(report["sessions"][0]["peak_occupied"], 1)

    def test_current_trace_uses_device_command_id(self):
        rows = self.rows()
        for row in rows:
            row["version"] = 3
            row["command_id"] = row.pop("transfer_id")
        self.assertEqual(self.analyze(rows)["append_commands"], 1)

    def test_early_async_completion_rejected(self):
        rows = self.rows()
        for row in rows:
            row["completion_policy"] = 2
        with self.assertRaisesRegex(ValueError, "ordering"):
            self.analyze(rows)

    def test_two_resident_fragments_share_one_physical_slot(self):
        rows = self.rows()
        rows += [dict(row, transfer_id=2, ns=row["ns"] + 1, grant_offset=4608, slot_bytes=9216)
                 for row in self.rows()]
        session = self.analyze(rows)["sessions"][0]
        self.assertEqual((session["peak_occupied"], session["peak_resident_fragments"]), (1, 2))
        self.assertEqual(session["slot_owned_sum_ms"], 8 / 1e6)
        rows += [dict(row, slot=1, transfer_id=3, ns=row["ns"] - 2) for row in self.rows()]
        session = self.analyze(rows)["sessions"][0]
        self.assertEqual((session["tail_fragments"], session["tail_received_during_other_consume"]), (1, 1))

    def test_incomplete_and_slot_overwrite(self):
        self.assertTrue(self.analyze(self.rows()[:-1])["issues"])
        rows = self.rows()
        rows += [dict(row, transfer_id=2) for row in self.rows()]
        with self.assertRaisesRegex(ValueError, "overwritten"):
            self.analyze(rows)


if __name__ == "__main__":
    unittest.main()
