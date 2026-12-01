from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from check_b8_exec_kv import actual_waits, attributed_waits


class ExecWaitTest(unittest.TestCase):
    def test_owner_attribution(self):
        row = dict(kv_lock_aggregate_ns=3, kv_lock_writeback_ns=7, kv_lock_virtual_ns=12,
                   waited_kv=True, kv_wait_virtual_ns=20, kv_prefix_to_ready_ns=15)
        writer_only = dict(row, kv_lock_aggregate_ns=0, waited_kv=False,
                           kv_wait_virtual_ns=0, kv_prefix_to_ready_ns=0)
        lock_only = dict(writer_only, kv_lock_aggregate_ns=1)
        totals = attributed_waits([row, writer_only, lock_only])
        self.assertEqual((totals["kv_count"], totals["kv_ns"], totals["writeback_ns"]), (2, 19, 21))
        self.assertIsNone(attributed_waits([{"waited_kv": True}]))
        for invalid in ({}, dict(row, kv_lock_virtual_ns=2), dict(row, kv_prefix_to_ready_ns=21)):
            with self.assertRaises(ValueError):
                attributed_waits([row, invalid])

    def test_count_each_exec_once(self):
        rows = [dict(waited_q=query, waited_kv=kv) for query, kv in
                [(False, False), (True, False), (False, True), (True, True), (False, True)]]
        self.assertEqual(actual_waits(rows),
                         "都没等=1，只等 Q=1，只等 KV=2，两者都等=1；至少等一个=4/5")

    def test_legacy_is_not_zero(self):
        self.assertIn("不能统计", actual_waits([{}]))

    def test_partial_or_malformed_trace(self):
        for row in ({}, {"waited_q": True}, {"waited_q": 0, "waited_kv": False}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                actual_waits([dict(waited_q=False, waited_kv=False), row])
