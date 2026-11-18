import json
from pathlib import Path
import tempfile
import unittest

from experiments.analyze_uring_trace import analyze, union_ns


class UringTraceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, rows, pid=12, submission_mode=None):
        path = self.root / f"uring.{pid}.jsonl"
        records = [dict(type="header", version=1, pid=pid, clock="CLOCK_MONOTONIC"), *rows,
                   dict(type="end", records=len(rows), write_errors=False)]
        if submission_mode:
            records[0]["submission_mode"] = submission_mode
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        return path

    def row(self, identity=1, shift=0):
        row = dict(type="request", id=identity, operation="write", fd=7, bytes=4096, offset=0,
                   status=4096, exception=False, owned_source=True)
        row.update({name + "_ns": value + shift for name, value in zip(
            ("created", "ready", "queued", "sqe", "submit_begin", "submit_end", "cqe", "released"),
            (100, 110, 120, 130, 140, 150, 200, 210))})
        return row

    def test_overlapping_requests_are_not_added_as_wall_time(self):
        report = analyze([self.write([self.row(), self.row(2, 50)])])
        stage = report["operations"]["write"]["stages"]["request_lifetime"]
        self.assertAlmostEqual(stage["sum_s"], 220e-9)
        self.assertAlmostEqual(stage["union_s"], 160e-9)
        self.assertEqual(report["peak_observed_inflight"], 2)
        self.assertEqual(report["peak_queued_owned_source_MiB"], 8192 / 1024**2)
        self.assertIsNone(report["software_stack_share"])
        self.assertEqual(report["submission_modes"], ["dispatcher"])
        self.assertEqual(report["operations"]["write"]["size_distribution"],
                         [dict(bytes=4096, KiB=4, requests=2)])

    def test_direct_submission_has_no_dispatcher_queue_stage(self):
        report = analyze([self.write([self.row()], submission_mode="caller_direct")])
        self.assertEqual(report["submission_modes"], ["caller_direct"])
        stages = report["operations"]["write"]["stages"]
        self.assertNotIn("dispatcher_queue", stages)
        self.assertAlmostEqual(stages["transport_admission"]["sum_s"], 10e-9)
        self.assertAlmostEqual(stages["admitted_to_sqe"]["sum_s"], 10e-9)

    def test_partial_error_and_exception_not_silently_successful(self):
        rows = [self.row(index) for index in (1, 2, 3)]
        rows[0]["status"] = 512
        rows[1]["status"] = -5
        rows[2].update(exception=True, cqe_ns=0)
        report = analyze([self.write(rows)])
        self.assertEqual(report["operations"]["write"]["failed"], 3)
        self.assertEqual(report["requests"], 3)

    def test_duplicate_missing_and_invalid_time_rejected(self):
        path = self.write([self.row()])
        with self.assertRaises(ValueError):
            analyze([path, path])
        row = self.row()
        row["cqe_ns"] = 100
        with self.assertRaises(ValueError):
            analyze([self.write([row])])
        path.write_text(path.read_text().rsplit("\n", 2)[0] + "\n")
        with self.assertRaises(ValueError):
            analyze([path])

    def test_process_id_and_phase_clipping(self):
        paths = [self.write([self.row()], pid=pid) for pid in (12, 13)]
        phases = self.root / "phase.json"
        phases.write_text(json.dumps(dict(clock="clock_gettime(CLOCK_MONOTONIC)", dropped=0,
            intervals=[dict(name="framework.decode_iterations_wall", start_ns=150, end_ns=300)])))
        report = analyze(paths, phases)
        self.assertEqual(report["requests"], 2)
        phase = report["phase_io_coverage"][0]
        self.assertAlmostEqual(phase["io_lifetime_union_s"], 60e-9)
        self.assertAlmostEqual(phase["outside_tracked_io_s"], 90e-9)
        self.assertEqual(union_ns([(1, 5), (2, 4), (6, 7)]), 5)

    def test_worker_exit_checkpoint_requires_all_requests_completed(self):
        path = self.write([self.row()])
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[-1].update(type="checkpoint", issued=1)
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        self.assertEqual(analyze([path])["requests"], 1)
        records[-1]["issued"] = 2
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        with self.assertRaises(ValueError):
            analyze([path])


if __name__ == "__main__":
    unittest.main()
