import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from sync_kv_delivery import analyze, fragment_groups, prefill_costs, receipt_bounds


class DeliveryTest(unittest.TestCase):
    def test_prefill_costs_excludes_decode_background_and_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = dict(session=7, source="device", input=True, operation=1, token_first=0,
                           bytes=4608, status=0, virtual=dict(dma_begin=20, dma_end=1020))
            events = [command, dict(command, token_first=1024), dict(command, operation=2),
                      dict(command, source="background_aggregate")]
            (root / "fdm-io-device.jsonl").write_text("\n".join(map(json.dumps, events)))
            timing = dict(phases=dict(prefill=dict(seconds=0.001)),
                          metrics={"prefill.kv_payload_pack_wall": dict(total_ns=500)},
                          cuda_diagnostics={"prefill.d2h.cuda_stream": dict(total_ns=900)})
            (root / "result.json").write_text(json.dumps(dict(timing=timing)))
            rows = [dict(phase="prefill", token=0, session=7, fragments=1, bytes=4096,
                         syscall_ns=8000, device_covered_ns=6000, gpu_pack=False)]
            output = StringIO()
            with redirect_stdout(output):
                prefill_costs(root, rows)
            self.assertIn("25.00% of pwrite", output.getvalue())
            rows[0]["gpu_pack"] = True
            timing["metrics"].clear()
            timing["cuda_diagnostics"] = {f"prefill.{name}.cuda_stream": dict(total_ns=500)
                                          for name in ("gpu_payload_pack", "packet_d2h")}
            (root / "result.json").write_text(json.dumps(dict(timing=timing)))
            with redirect_stdout(output):
                prefill_costs(root, rows)
            self.assertIn("D2H into packet", output.getvalue())
            rows[0]["fragments"] = 2
            with self.assertRaisesRegex(ValueError, "coverage"):
                prefill_costs(root, rows)

    def test_last_arrival_not_last_command_and_unrelated_clock_origin(self):
        fragments = [(800000, 860000, 865000, 512, 1), (810000, 825000, 830000, 512, 1)]
        self.assertEqual(receipt_bounds(100000, 190000, fragments), (159000, 186000, 60000))
        with self.assertRaisesRegex(ValueError, "exceed"):
            receipt_bounds(100000, 110000, fragments)

    def test_reject_consumed_policy(self):
        with self.assertRaisesRegex(ValueError, "RECEIVED"):
            fragment_groups([dict(session=7, clock="device_virtual_ns", completion_policy=2)], 7)

    def test_sync_b8_old_and_new_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "trace"
            trace.mkdir()
            def save(path, data):
                path.write_text(json.dumps(data))

            def lines(path, data):
                path.write_text("\n".join(map(json.dumps, data)))

            save(trace / "capture.json", dict(command_exit=0, trace_clock="mono", lost_events=0,
                 reader_errors=[], clocksource_before="hpet", clocksource_after="hpet"))
            ctx = {"id": "vllm:1:0", "layer": 0, "rows": [
                dict(slot=slot, start=0, count=1024) for slot in range(8)]}
            def interval(name, start, end):
                return dict(name="prefill."+name, start_ns=start, end_ns=end, request=ctx)
            spans = [interval("d2h_enqueue_wall", 1000, 3000), interval("d2h_wait_wall", 4000, 5000)]
            packets, commands, ftrace = [], [], []
            for slot in range(8):
                base = 20000 + slot * 20000
                spans.append(interval("kv_payload_pack_wall", base-5000, base-1000))
                packets.append(dict(session=7, request=ctx, phase="prefill", success=True, bytes=1024,
                    tid=2, completion_boundary="write_return", start_ns=base-500, end_ns=base+10500))
                for evt, offset in (("queued", 2000), ("received", 6000), ("completed", 8800)):
                    commands.append(dict(clock="device_virtual_ns", command_id=slot+1, generation=1,
                        controller=0, session=7, completion_policy=1, failed=False, operation=1, layer=0,
                        batch=slot, token_first=0, token_count=1024, payload_bytes=512, event=evt,
                        ns=1000000+base+offset))
                for offset, msg in ((0, "sys_enter_pwrite64: fd: 1"),
                                    (1000, "fdmfs_rw_begin: offset=0 bytes=1024 name=kv_buffer_data"),
                                    (10000, "sys_exit_pwrite64: ret: 1024")):
                    ftrace.append(f"worker-2 [0] .... 0.{base+offset:09d}: {msg}")
            lines(trace / "packets.jsonl", packets)
            lines(root / "fdm-slots.jsonl", commands)
            (trace / "guest.trace").write_text("\n".join(ftrace))
            save(root / "result.json", dict(timing=dict(phases={}), drain=[dict(statistics=dict(
                client_append_commands=8, device_fragment_commands=8))]))
            profile = dict(intervals=spans, clocksource="hpet", clock="CLOCK_MONOTONIC", dropped=0)
            save(trace / "phase-intervals.json", profile)
            rows, _ = analyze(root, False)
            self.assertEqual([r["rank"] for r in rows], list(range(1, 9)))
            self.assertFalse(rows[0]["observed"])
            with self.assertRaisesRegex(ValueError, "readiness"):
                analyze(root, True)
            spans.append(interval("kv_ready_observed", 250, 250))
            save(trace / "phase-intervals.json", profile)
            self.assertEqual(analyze(root, True)[0][0]["pre_copy_ns"], 750)
            for span in spans:
                span["name"] = span["name"].replace("kv_payload_pack_wall", "append_wall").replace(
                    "prefill.d2h_enqueue_wall", "prefill.pack_and_d2h_enqueue_wall")
            save(trace / "phase-intervals.json", profile)
            self.assertTrue(all(row["gpu_pack"] for row in analyze(root, True)[0]))
            commands[1]["payload_bytes"] = 256
            lines(root / "fdm-slots.jsonl", commands)
            with self.assertRaisesRegex(ValueError, "payload"):
                analyze(root, True)
