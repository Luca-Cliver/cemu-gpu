import json
from pathlib import Path
import tempfile
import unittest

from experiments.analyze_fdm_slots import EVENTS, analyze


class FdmSlotTraceTest(unittest.TestCase):
    def rows(self, transfer=1, slot=0, shift=0, session=11):
        return [dict(version=1, clock="device_virtual_ns", event=event, ns=shift + index * 1000000,
            controller=0, session=session, generation=1, transfer_id=transfer, slots=2,
            slot=4294967295 if event == "queued" else slot, failed=False,
            packet_id=transfer + 100, bytes=4096, operation=1, batch=0, layer=0,
            token_first=0, token_count=1) for index, event in enumerate(EVENTS)]

    def report(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slots.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return analyze(path)

    def test_overlapping_normal_rescue_and_reuse(self):
        report = self.report(self.rows() + self.rows(2, 1) + self.rows(3, shift=6000000))
        self.assertEqual(report["complete_packets"], 3)
        self.assertEqual(report["sessions"][0]["peak_occupied_slots"], 2)
        self.assertEqual(report["sessions"][0]["peak_waiting_packets"], 2)
        self.assertEqual(report["slots"][0]["packets"], 2)
        self.assertTrue(report["slots"][1]["rescue"])
        self.assertEqual(report["stages"]["slot_owned_ms"]["sum_ms"], 15)
        self.assertEqual(report["stages"]["admission_wait_ms"]["mean_ms"], 1)

    def test_incomplete_and_failed_are_visible(self):
        rows = self.rows()[:-1] + self.rows(2, 1)
        rows[-1]["failed"] = True
        report = self.report(rows)
        self.assertEqual(report["complete_packets"], 0)
        self.assertEqual(len(report["issues"]), 2)

    def test_invalid_reuse_duplicate_clock_and_order(self):
        with self.assertRaises(ValueError):
            self.report(self.rows() + self.rows(2))
        with self.assertRaises(ValueError):
            self.report(self.rows() + self.rows())
        rows = self.rows()
        rows[2]["ns"] = 0
        with self.assertRaises(ValueError):
            self.report(rows)
        rows = self.rows()
        rows[0]["clock"] = "host"
        with self.assertRaises(ValueError):
            self.report(rows)

    def test_session_isolation_and_empty_trace(self):
        report = self.report(self.rows() + self.rows(session=12))
        self.assertEqual(len(report["slots"]), 2)
        self.assertEqual(len(report["sessions"]), 2)
        with self.assertRaises(ValueError):
            self.report([])


if __name__ == "__main__":
    unittest.main()
