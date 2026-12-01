import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from analyze_ingress_idle import analyze


class IngressIdleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.poll = self.folder / "fdm-ingress.csv"
        fields = dict(session=1, clock="device_virtual_ns", failed=False, completion_policy=1,
                      controller=0, generation=1, command_id=1, slots=2, operation=1, token_first=0)
        events = dict(queued=10, granted=30, received=35, consume_begin=36, consumed=40)
        (self.folder / "fdm-slots.jsonl").write_text("".join(
            json.dumps(dict(fields, event=name, ns=ns)) + "\n" for name, ns in events.items()))
        (self.folder / "fdm-io-device.jsonl").write_text(json.dumps(dict(
            fields, source="device", input=True, virtual=dict(dma_begin=31, dma_end=34))))

    def test_backlog_only_and_lock_fallback(self):
        self.poll.write_text("1,poll,15,16,20,25,36\n")
        report = analyze(self.folder, self.poll)
        self.assertEqual(report["idle_ns"], 20)
        self.assertEqual(report["breakdown_ns"], dict(outside_recorded_claim_poll=5,
            **{"poll.before_mutex": 1, "poll.rx_lock": 4, "poll.metadata_lock": 5,
               "poll.queue_work": 5}))
        self.assertEqual(analyze(self.folder)["breakdown_ns"], {})

    def test_missing_poll_is_not_attributed_to_scheduler(self):
        self.poll.write_text("2,poll,15,16,20,25,36\n")
        with self.assertRaisesRegex(ValueError, "Missing poll"):
            analyze(self.folder, self.poll)
