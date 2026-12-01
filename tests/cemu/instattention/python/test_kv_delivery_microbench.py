import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import kv_delivery_microbench as bench


class DeliveryReportTest(unittest.TestCase):
    def test_entry_report_without_device_layer(self):
        stages = ("prepare_ns", "copy_join_ns", "publish_ns")
        sample = dict(entry_slot_state="两槽已空", pwrite_guest_ns=20000, decode_front_device_ns=None)
        sample.update({"decode_host_" + stage: 8000 for stage in stages})
        for available in (True, False):
            if not available:
                del sample["decode_host_publish_ns"]
            output = io.StringIO()
            with redirect_stdout(output):
                bench.report_entry_groups([sample], stages)
            self.assertEqual(output.getvalue().splitlines()[2].split(),
                             ["两槽已空", "1", "20.0", *(["24.0", "1.20x"] if available else ["N/A", "N/A"])])
            self.assertIn("前包未消费完: 0 包", output.getvalue())

    def test_syscall_entry_slot_bounds(self):
        state = lambda previous: bench.entry_slot_state(previous, 20000, 30000, 18000)
        self.assertEqual(state(None), "两槽已空")
        self.assertEqual(state(9999), "两槽已空")
        for previous in (10000, 15000, 20000):
            self.assertEqual(state(previous), "边界不确定")
        self.assertEqual(state(20001), "前包未消费完")

    def test_page_stage_groups(self):
        stages = ("prepare_ns", "copy_join_ns", "publish_ns")
        rows = {(layer, token): dict(zip(stages, (100, 40, 60 if token == 527 else 20)))
                for layer in range(40) for token in range(512, 528)}
        with redirect_stdout(io.StringIO()):
            groups = bench.summarize_page_stages(rows, 16, stages)
        self.assertEqual([group["count"] for group in groups.values()], [40, 560, 40, 640])
        self.assertEqual(groups["全部"]["total_ns"]["publish_ns"], 40 * (15 * 20 + 60))
        for row in rows.values():
            row.update(dict.fromkeys(bench.REFRESH_FIELDS, 0))
            row.update(refresh_calls=10, refresh_unchanged=9, channel_k_lookups=160, channel_k_trailing=140)
        with redirect_stdout(io.StringIO()):
            groups = bench.summarize_page_stages(rows, 16, stages)
        self.assertEqual(groups["页内追加"]["refresh_totals"]["channel_k_trailing"], 560 * 140)

    def test_pacing_only_between_decode_packets(self):
        schedule = [(0, 512), (1, 512), (0, 513)]
        with patch.object(bench, "sleep") as pause:
            self.assertEqual(list(bench.paced_decode(schedule, 0)), schedule)
            packets = bench.paced_decode(schedule, 10)
            self.assertEqual(next(packets), schedule[0])
            pause.assert_not_called()
            self.assertEqual(list(packets), schedule[1:])
            self.assertEqual(pause.call_count, 2)
            pause.assert_called_with(0.01)

    def test_gap_report(self):
        with tempfile.TemporaryDirectory() as directory:
            roots, traces = [], []
            for gap in (0, 10):
                root = Path(directory) / str(gap)
                (root / "trace").mkdir(parents=True)
                (root / "trace" / "guest.trace").touch()
                roots.append(root)
                period = gap * 1_000_000 + 30000
                calls = [dict(enter=index * period, exit=index * period + 20000) for index in range(42)]
                traces.append(calls)
                packets = [dict(start=call["enter"], returned=call["exit"], token=512 if index else 0)
                           for index, call in enumerate(calls[:-1])]
                result = dict(layers=40, batch=1, prompt=512, steps=1, order="step-major", copy_threads=None,
                              statistics=dict(session_id=8), packets=packets)
                if gap:
                    result["decode_gap_ms"] = gap
                (root / "result.json").write_text(json.dumps(result))
                times = dict(pwrite_guest=dict(count=40, average_us=20), dma_device=dict(count=40, average_us=8),
                             front_device=dict(count=40, total_seconds=0.0004))
                (root / "summary.json").write_text(json.dumps(dict(decode=times)))
                events = [dict(session=8, command_id=index, operation=1, token_first=512, event=event, ns=ns)
                          for index in range(40) for event, ns in
                          (("queued", 5000), ("granted", 7000), ("received", 15000), ("consumed", 30000))]
                (root / "fdm-slots.jsonl").write_text("\n".join(map(json.dumps, events)))
            output = io.StringIO()
            with patch.object(bench, "parse_guest", side_effect=traces), redirect_stdout(output):
                bench.compare_gap(roots)
            self.assertEqual(output.getvalue().splitlines()[2].split(),
                             ["10", "40/40", "10010.0", "20.0", "2.0", "8.0", "15.0", "10.0"])

    def test_order_sweep(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = []
            for order in ("layer-major", "step-major"):
                root = Path(directory) / order
                root.mkdir()
                roots.append(root)
                schedule = list(bench.decode_schedule(40, 512, 16, order))
                self.assertEqual(schedule[:2], [(0, 512), (0, 513) if order == "layer-major" else (1, 512)])
                self.assertEqual(sorted(schedule), [(layer, token) for layer in range(40) for token in range(512, 528)])
                packets = [dict(layer=layer, slot=slot, token=0) for layer in range(40) for slot in range(32)]
                packets.extend(dict(layer=layer, slot=0, token=token) for layer, token in schedule)
                result = dict(layers=40, batch=32, prompt=512, steps=16, order=order, copy_threads=None, packets=packets)
                (root / "result.json").write_text(json.dumps(result))
                times = dict(pwrite_guest=dict(count=640, total_seconds=0.64),
                             front_device=dict(count=700, total_seconds=1.28),
                             dma_device=dict(count=700, total_seconds=0.32))
                (root / "summary.json").write_text(json.dumps(dict(decode=times)))
            output = io.StringIO()
            with redirect_stdout(output):
                bench.compare_order(roots)
            self.assertEqual(output.getvalue().splitlines()[-1].split(),
                             ["step-major", "640", "700", "1000.0", "500.0", "2000.0"])
            packets[-1] = packets[-2]
            (roots[-1] / "result.json").write_text(json.dumps(result))
            with redirect_stdout(output), self.assertRaisesRegex(ValueError, "packet sequence"):
                bench.compare_order(roots)

    def test_multifragment_endpoint_can_follow_pwrite_return(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace"
            trace.mkdir()
            (trace / "guest.trace").touch()
            (trace / "capture.json").write_text(json.dumps(dict(command_exit=0, lost_events=0, reader_errors=[],
                clocksource_before="hpet", clocksource_after="hpet")))
            (root / "result.json").write_text(json.dumps(dict(statistics=dict(session_id=8),
                packets=[dict(slot=0, token=0, start=60000, staged=80000, returned=141000)],
                cuda_ns={"prefill.gpu_payload_pack.cuda_stream": 5000, "prefill.packet_d2h.cuda_stream": 8000})))
            packet = dict(success=True, session=8, layer=0, batch=0, token_first=0, phase="prefill", bytes=1536,
                          payload_bytes=1024, completion_boundary="write_return", tid=7, start_ns=99000, end_ns=141000)
            (trace / "packets.jsonl").write_text(json.dumps(packet) + "\n" + json.dumps(dict(packet, phase="drain", start_ns=190000)))
            slots, io = [], []
            for command in (1, 2):
                offset = command * 1000
                for event, ns in (("queued", 1000), ("received", 11000), ("completed", 16000), ("consumed", 61000)):
                    slots.append(dict(event=event, ns=ns+offset, session=8, generation=1, controller=0,
                                      command_id=command, completion_policy=1, clock="device_virtual_ns", failed=False,
                                      operation=1, layer=0, batch=0, token_first=0, token_count=1, payload_bytes=512))
                device = dict(session=8, input=True, operation=1, status=0, token_first=0)
                io.extend([dict(device, source="device", virtual=dict(dma_begin=4000, dma_end=9000)),
                           dict(device, source="background_aggregate", aggregate_ns=44000)])
            for name, rows in (("fdm-slots", slots), ("fdm-io-device", io)):
                (root / (name + ".jsonl")).write_text("\n".join(map(json.dumps, rows)))
            call = dict(tid=7, bytes=1536, returned=1536, enter=100000, exit=140000)
            with patch.object(bench, "parse_guest", return_value=[call, dict(call, enter=195000)]):
                bench.report(root)
            with (root / "per-packet.csv").open() as source:
                row, = csv.DictReader(source)
            self.assertEqual(int(row["fragments"]), 2)
            self.assertEqual(int(row["start_to_consumed_low_ns"]) - int(row["start_to_received_low_ns"]), 50000)
            self.assertGreater(int(row["start_to_consumed_low_ns"]), 140000 - 60000)
            self.assertEqual(json.loads((root / "summary.json").read_text())["prefill"]["front_device"]["count"], 2)
