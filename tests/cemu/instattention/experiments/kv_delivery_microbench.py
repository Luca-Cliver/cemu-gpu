"""Synchronous GPU KV delivery; write and report run inside the Guest."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import tempfile
import shutil
from time import perf_counter_ns, sleep
from types import SimpleNamespace

from pwrite_stack_trace import json_lines, parse_guest, summarize
from sync_kv_delivery import fragment_groups, receipt_bounds, require

REFRESH_KINDS = ("token_k", "channel_k", "token_v")
REFRESH_FIELDS = ("refresh_calls", "refresh_unchanged", *(
    f"{kind}_{name}" for kind in REFRESH_KINDS for name in ("lookups", "trailing", "advanced", "tokens")))

def decode_schedule(layers, prompt, steps, order):
    tokens = range(prompt, prompt + steps)
    if order == "layer-major":
        return ((layer, token) for layer in range(layers) for token in tokens)
    require(order == "step-major", "unknown Decode order")
    return ((layer, token) for token in tokens for layer in range(layers))


def paced_decode(schedule, gap_ms):
    for index, coordinate in enumerate(schedule):
        if index and gap_ms:
            sleep(gap_ms / 1000)
        yield coordinate


def write(root, batch, prompt, steps, copy_threads=None, order=None, gap_ms=0, refresh_probe=False):
    import torch
    from _cemu_client import KvPacketPool
    from cemu_flexgen.fdm_kvbuffer_store import FDM_KVbuffer, MAX_DECODE_ROWS, sync_bank_bytes
    from cemu_flexgen.sparf_group_capacity import plan_group_capacity
    from cemu_flexgen.sparf_group_layout import SparfGroupLayout
    from native_kv_client import LinuxTransport, require_fresh_namespace
    from phase_profiler import PhaseProfiler, profile_tensor_scope
    from vllm_adapter.prefill_pack import PrefillPacketPacker

    require(1 <= batch <= MAX_DECODE_ROWS and prompt > 0 and steps > 0, "invalid workload")
    require(gap_ms >= 0 and (not gap_ms or order == "step-major"), "gap needs step-major Decode")
    require(os.environ.get("CEMU_FDM_IO_MODE") == "sync" and
            os.environ.get("CEMU_IO_BACKEND") == "ioctl", "requires synchronous pwrite")
    transport = LinuxTransport("/dev/ng0n1")
    try:
        require_fresh_namespace(transport)
    finally:
        transport.close()
    layers = 40 if order else 1
    require(not order or copy_threads is None or (order == "step-major" and copy_threads == 1),
            "multi-layer copy profiling requires step-major single-thread Decode")
    require(not refresh_probe or (copy_threads == 1 and order == "step-major" and not gap_ms),
            "refresh probe needs continuous 40-layer single-thread Decode")
    heads, dim = 40, 128
    layout = SparfGroupLayout(dim, 8)
    plan = plan_group_capacity(num_layers=layers, batch_size=batch, num_kv_heads=heads,
                               head_dim=dim, element_bytes=2, page_bytes=4096,
                               channels_per_page=8, max_seq_len=prompt + steps)
    wire = 512 + 4 * heads * dim * max(prompt, batch)
    bank = sync_bank_bytes(wire, int(os.environ["CEMU_FDM_FRAGMENT_BYTES"]))
    data_bytes = plan.pool_bytes + ((2 * bank + 4095) // 4096) * 4096
    settings = dict(line.split("=", 1) for line in (root / "launch-settings.txt").read_text().splitlines() if "=" in line)
    meta_bytes = (512 if order else 64) << 20
    if order:
        require(plan.pages <= int(settings["native_page_limit"]) and
                plan.pool_bytes <= int(Path("/sys/class/block/nvme0n1/size").read_text()) * 512,
                "40-layer test exceeds native NVM capacity")
        space = os.statvfs("/mnt/fdm0")
        available = space.f_bavail * space.f_frsize if space.f_blocks else int(
            Path("/sys/class/block/nvme0m2/size").read_text()) * 512
        require(data_bytes + meta_bytes <= available, "40-layer test exceeds available FDM capacity")
    operator = "fdm_kv_aggregate.so" if copy_threads is None else f"fdm_copy{copy_threads}.so"
    if refresh_probe:
        operator = "fdm_refresh_probe.so"
    program = Path(settings["program"]).with_name(operator)
    profiler = PhaseProfiler(stack=True)
    packer = PrefillPacketPacker(1)
    work = [SimpleNamespace(offset=0, count=prompt)]
    decode_pool = KvPacketPool.pinned(1)
    torch.manual_seed(123)
    prefill = torch.randn((prompt, 3, heads, dim), device="cuda", dtype=torch.float16)
    decode = torch.randn((batch, 3, heads, dim), device="cuda", dtype=torch.float16)
    scratch = decode.new_empty((2, batch, heads, dim))

    def prepare_decode(detail):
        packet = decode_pool.reserve(1, batch * heads, 2 * dim)
        host = packet.payload_view().view("float16").reshape(2, batch, heads, dim)
        with profile_tensor_scope(detail, "decode.gpu_payload_pack", decode.device):
            torch.stack((decode[:, 1], decode[:, 2]), out=scratch)
        with profile_tensor_scope(detail, "decode.packet_d2h", decode.device):
            torch.from_numpy(host).copy_(scratch, non_blocking=True)
        return packet, host

    def prepare_prefill(detail):
        return packer.enqueue(work, prefill[:, 1], prefill[:, 2], detail)[0]

    # 预热 pinned 租约和 GPU scratch；核对实际发包的 K/V 顺序，不计数据生成或预热。
    for prepare, tensor in ((prepare_prefill, prefill), (prepare_decode, decode)):
        packet, host = prepare(None)
        torch.cuda.synchronize()
        expected = tensor[:, 1:3].permute(1, 0, 2, 3)
        if prepare == prepare_prefill:
            expected = expected.transpose(1, 2)
        require(torch.equal(torch.from_numpy(host), expected.cpu()), "packed K/V mismatch")
        del packet, host
    rows = []
    def send(store, layer, slot, token):
        grouped = token > 0
        coords = [(index, token) for index in range(batch)] if grouped else ()
        start = perf_counter_ns()
        packet, host = prepare_decode(profiler) if grouped else prepare_prefill(profiler)
        torch.cuda.current_stream().synchronize()
        staged = perf_counter_ns()
        keys, values = host.reshape(2, 1, batch * heads, dim) if grouped else host.transpose(0, 2, 1, 3)
        store.append_batch((slot * layers + layer) * heads, token, keys, values, prepared=packet, decode_rows=coords)
        rows.append(dict(layer=layer, slot=slot, token=token, start=start, staged=staged, returned=perf_counter_ns()))

    with tempfile.TemporaryDirectory(dir="/mnt/fdm0", prefix="kv-delivery-") as directory:
        with FDM_KVbuffer(layout, batch, layers, heads, prompt + steps, 1, directory,
                          meta_bytes=meta_bytes, data_bytes=data_bytes, input_bytes=wire,
                          aggregate_program=program, direct_pack=True, gpu_prefill_pack=True) as store:
            for layer in range(layers):
                for slot in range(batch):
                    send(store, layer, slot, 0)
            schedule = decode_schedule(layers, prompt, steps, order or "layer-major")
            for layer, token in paced_decode(schedule, gap_ms):
                send(store, layer, 0, token)
            store.drain()
            stats = store.statistics()
            require(stats["sealed"] and not stats["failed"] and stats["accepted_stream0"] == prompt + steps
                    and stats["client_grouped_decode_packets"] == layers * steps
                    and stats["appended_head_tokens"] == layers * batch * heads * (prompt + steps),
                    "incomplete aggregation: " + str(stats))
    (root / "result.json").write_text(json.dumps(dict(batch=batch, prompt=prompt, steps=steps, layers=layers, order=order,
        statistics=stats, packets=rows, copy_threads=copy_threads, token_page_capacity=plan.token_group_tokens,
        decode_gap_ms=gap_ms, refresh_probe=refresh_probe, cuda_ns={metric.name: metric.total_ns for metric in
        profiler.snapshot() if metric.name.endswith(".cuda_stream")}), indent=2) + "\n")


def summarize_page_stages(stage_rows, capacity, stages):
    groups = defaultdict(list)
    for (_, token), values in stage_rows.items():
        offset = token % capacity
        group = "开页" if offset == 0 else "满页" if offset == capacity - 1 else "页内追加"
        groups[group].append(values)
    groups["全部"] = list(stage_rows.values())
    report = {}
    print("Decode 每应用包（Host，微秒；括号为占三项总耗时的比例）")
    print("位置       包数      准备              复制              发布")
    for group in ("开页", "页内追加", "满页", "全部"):
        if group not in groups:
            continue
        entries = groups[group]
        totals = {stage: sum(row[stage] for row in entries) for stage in stages}
        total = sum(totals.values())
        require(total > 0, "empty Decode stage timing")
        report[group] = dict(count=len(entries), total_ns=totals)
        detail = "  ".join(f"{value/len(entries)/1000:8.1f} ({value/total:5.1%})" for value in totals.values())
        print(f"{group:6} {len(entries):4} {detail}")
    if "refresh_calls" in next(iter(stage_rows.values())):
        print("committed 重检（每应用包均值；未推进=三个布局均未前进）")
        for group, item in report.items():
            count = item["count"]
            totals = {field: sum(entry[field] for entry in groups[group]) for field in REFRESH_FIELDS}
            item["refresh_totals"] = totals
            print(f"{group}: 重检={totals['refresh_calls']/count:.1f} 未推进={totals['refresh_unchanged']/count:.1f}")
            for kind in REFRESH_KINDS:
                lookups, trailing, advanced, tokens = (totals[f"{kind}_{name}"] for name in
                                                       ("lookups", "trailing", "advanced", "tokens"))
                print(f"  {kind:9} 查页={lookups/count:.1f} 首个阻挡页之后={trailing/count:.1f}"
                      f" ({trailing/lookups if lookups else 0:.1%}) 推进次数={advanced/count:.1f} 推进token={tokens/count:.1f}")
    return report


def entry_slot_state(previous_consumed, first_queued, last_completed, syscall_ns):
    # 同步调用包住设备命令。把整个未覆盖时长都放在入队前，得到最保守的 syscall 入口下界。
    earliest_enter = last_completed - syscall_ns - 2000
    if previous_consumed is None or previous_consumed < earliest_enter:
        return "两槽已空"
    if previous_consumed > first_queued:
        return "前包未消费完"
    return "边界不确定"


def report_entry_groups(samples, stages):
    if not samples:
        return
    if all(row["decode_front_device_ns"] is not None for row in samples):
        field = "decode_front_device_ns"
        source = "设备前台聚合"
    elif all(all(row.get("decode_host_" + stage) is not None for stage in stages) for row in samples):
        field = None
        source = "Host 算子准备+复制+发布（三项之和，不含外围）"
    else:
        field = None
        source = None
    print(f"Decode 按 pwrite 入口分组（微秒/应用包；前台口径：{source or '无法逐包归因'}）")
    print("入口状态          包数    pwrite    前台聚合   聚合/pwrite")
    for state in ("两槽已空", "前包未消费完", "边界不确定"):
        group = [row for row in samples if row["entry_slot_state"] == state]
        if not group:
            print(f"{state}: 0 包")
            continue
        wall = sum(row["pwrite_guest_ns"] for row in group)
        detail = "      N/A       N/A"
        if source:
            front = sum(row[field] if field else sum(row["decode_host_" + stage] for stage in stages)
                        for row in group)
            detail = f"{front/len(group)/1000:9.1f} {front/wall:9.2f}x"
        print(f"{state:10} {len(group):5} {wall/len(group)/1000:9.1f} {detail}")


def report(root):
    result = json.loads((root / "result.json").read_text())
    session = result["statistics"]["session_id"]
    trace = root / "trace"
    capture = json.loads((trace / "capture.json").read_text())
    require(capture["command_exit"] == 0 and not capture["lost_events"] and not capture["reader_errors"]
            and capture["clocksource_before"] == capture["clocksource_after"] == "hpet", "invalid Guest trace")
    slots = [row for row in json_lines(root / "fdm-slots.jsonl") if row["session"] == session]
    groups = fragment_groups(slots, session)
    ends = {row["command_id"]: row["ns"] for row in slots if row["event"] == "consumed"}
    last = defaultdict(int)
    for row in slots:
        if row["event"] == "received" and row["operation"] == 1:
            coord = row["layer"], row["batch"], row["token_first"]
            require(ends[row["command_id"]] >= row["ns"], "invalid consumed stamp")
            last[coord] = max(last[coord], ends[row["command_id"]])
    with (trace / "guest.trace").open() as source:
        calls = sorted(parse_guest(source), key=lambda call: call["enter"])
    packets = sorted(json_lines(trace / "packets.jsonl"), key=lambda packet: packet["start_ns"])
    require(len(calls) == len(packets) == len(result["packets"]) + 1 and packets[-1]["phase"] == "drain",
            "missing pwrite/APPEND/DRAIN")
    metrics = defaultdict(lambda: defaultdict(list))
    samples = []
    counts = defaultdict(int)
    previous_consumed = None
    for call, packet, sample in zip(calls[:-1], packets[:-1], result["packets"]):
        coord = packet["layer"], packet["batch"], packet["token_first"]
        require(coord == (sample.get("layer", 0), sample["slot"], sample["token"]) and packet["session"] == session
                and packet["success"] and packet["completion_boundary"] == "write_return"
                and call["tid"] == packet["tid"] and call["returned"] == call["bytes"] == packet["bytes"]
                and packet["start_ns"] - 1000 <= call["enter"] <= call["exit"] <= packet["end_ns"] + 1000,
                "mismatched packet and syscall")
        parts = groups.pop(coord)
        require(sum(part[3] for part in parts) == packet["payload_bytes"], "incomplete APPEND payload")
        phase = packet["phase"]
        counts[phase] += len(parts)
        times = metrics[phase]
        times["gpu_pack_d2h_guest"].append(sample["staged"] - sample["start"])
        times["pwrite_guest"].append(call["exit"] - call["enter"])
        # 以同步 pwrite 包住的设备接收时间作锚，再在同一设备钟上延伸至最后一片 consumed。
        low, high, _ = receipt_bounds(call["enter"], call["exit"], parts)
        after_rx = last[coord] - max(part[1] for part in parts)
        times["start_to_received_low"].append(low - sample["start"])
        times["start_to_received_high"].append(high - sample["start"])
        times["start_to_consumed_low"].append(low + after_rx - sample["start"])
        times["start_to_consumed_high"].append(high + after_rx - sample["start"])
        samples.append(dict(phase=phase, layer=coord[0], slot=sample["slot"], token=sample["token"],
                            fragments=len(parts), **{name + "_ns": values[-1] for name, values in times.items()}))
        samples[-1]["entry_slot_state"] = entry_slot_state(previous_consumed, min(part[0] for part in parts),
                                                           max(part[2] for part in parts), call["exit"] - call["enter"])
        previous_consumed = max(previous_consumed or 0, last[coord])
    require(not groups, "unexpected APPEND fragments")
    decode_front = defaultdict(int)
    located_fragments = defaultdict(int)
    for row in json_lines(root / "fdm-io-device.jsonl"):
        if row.get("session") != session or row.get("operation") != 1 or not row.get("input"):
            continue
        require(row["status"] == 0, "failed device command")
        times = metrics["decode" if row["token_first"] else "prefill"]
        if row["source"] == "background_aggregate":
            times["front_device"].append(row["aggregate_ns"])
            if row["token_first"]:
                layer = row.get("aggregate_location", {}).get("layer", 0 if result.get("layers", 1) == 1 else None)
                if layer is not None:
                    decode_front[layer, row["token_first"]] += row["aggregate_ns"]
                    located_fragments[layer, row["token_first"]] += 1
        elif row["source"] == "device":
            timing = row["virtual"]
            require(0 < timing["dma_begin"] <= timing["dma_end"], "invalid DMA stamps")
            times["dma_device"].append(timing["dma_end"] - timing["dma_begin"])
    summary = {}
    for phase, times in metrics.items():
        require(len(times["front_device"]) == len(times["dma_device"]) == counts[phase], "incomplete device trace")
        summary[phase] = {name: summarize(values) for name, values in times.items()}
        print(f"{phase}: APPEND={len(times['pwrite_guest'])}, fragments={counts[phase]}")
        for name, values in summary[phase].items():
            print(f"  {name}: sum={values['total_seconds']*1000:.3f} ms, mean={values['average_us']:.1f} us")
        print(f"  front / pwrite (duration sums, not wall share): "
              f"{sum(times['front_device']) / sum(times['pwrite_guest']):.2f}x")
        for suffix in ("gpu_payload_pack", "packet_d2h"):
            print(f"  {suffix} (CUDA stream): {result['cuda_ns'][phase+'.'+suffix+'.cuda_stream']/1e6:.3f} ms")
    threads = result.get("copy_threads")
    stages = ("prepare_ns", "copy_join_ns", "publish_ns")
    stage_rows = defaultdict(lambda: defaultdict(int))
    if threads:
        local = root / "decode-copy.csv"
        if not local.exists():
            shutil.copyfile(root.parent / f"fdm-io-device.jsonl.{session}.copy.csv", local)
        with local.open() as source:
            for entry in csv.DictReader(source):
                require(int(entry["threads"]) == threads, "wrong copy operator trace")
                require(result.get("layers", 1) == 1 or "layer" in entry, "multi-layer copy trace missing layer")
                coord = int(entry.get("layer", 0)), int(entry["token"])
                stage_rows[coord]["commands"] += 1
                fields = REFRESH_FIELDS if result.get("refresh_probe") else ()
                for name in ("vectors", *stages, *fields):
                    stage_rows[coord][name] += int(entry[name])
        require(set(stage_rows) == {(sample["layer"], sample["token"]) for sample in samples
                                    if sample["phase"] == "decode"}, "copy trace packet coordinates disagree")
    for sample in samples:
        coord = sample["layer"], sample["token"]
        sample["decode_front_device_ns"] = (decode_front[coord] if sample["phase"] == "decode"
                                             and located_fragments[coord] == sample["fragments"] else None)
        if threads:
            values = stage_rows.get((sample["layer"], sample["token"])) if sample["phase"] == "decode" else None
            if sample["phase"] == "decode":
                require(values and values["commands"] == sample["fragments"] and
                        values["vectors"] == 2 * result["batch"] * 40, "incomplete copy plan/trace")
            for name in stages:
                sample["decode_host_" + name] = values[name] if values else None
    if threads:
        summary["decode_copy_host"] = {name: summarize([row[name] for row in stage_rows.values()])
                                       for name in stages}
        if result.get("layers", 1) > 1:
            summary["decode_page_stages"] = summarize_page_stages(stage_rows, result["token_page_capacity"], stages)
    decode_samples = [sample for sample in samples if sample["phase"] == "decode"]
    report_entry_groups(decode_samples, stages)
    with (root / "per-packet.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=samples[0].keys())
        writer.writeheader()
        writer.writerows(samples)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def compare(roots):
    print("Decode 每包均值(us)     片段数    pwrite    前台总计    准备    复制+汇合    发布")
    reference = None
    for expected, root in zip((0, 1, 2, 4), roots, strict=True):
        result = json.loads((root / "result.json").read_text())
        summary = json.loads((root / "summary.json").read_text())
        signature = result["batch"], result["prompt"], result["steps"]
        require(result["copy_threads"] == expected and signature == (reference or signature),
                "sweep geometry or mode mismatch")
        reference = signature
        times = summary["decode"]
        calls = times["pwrite_guest"]["count"]
        require(calls == result["steps"], "incomplete Decode phase")
        front = times["front_device"]["total_seconds"] * 1e6 / calls
        stages = summary.get("decode_copy_host", {})
        detail = "  ".join(f"{stages[name]['average_us']:9.1f}" if stages else "        -"
                           for name in ("prepare_ns", "copy_join_ns", "publish_ns"))
        print(f"{'原版' if not expected else str(expected)+'线程':>12} "
              f"{times['front_device']['count']:9} {times['pwrite_guest']['average_us']:9.1f}"
              f" {front:10.1f} {detail}")
    print("pwrite=Guest HPET；前台总计=设备虚拟钟；准备/复制+汇合/发布=Host 单调钟，不跨钟相减。")


def compare_order(roots):
    reference = None
    print("Decode 每应用包均值 (us)   包数   片段数    pwrite      DMA    前台聚合")
    for order, root in zip(("layer-major", "step-major"), roots, strict=True):
        result = json.loads((root / "result.json").read_text())
        layers, batch, prompt, steps = (result[key] for key in ("layers", "batch", "prompt", "steps"))
        signature = layers, batch, prompt, steps
        require(layers == 40 and result["order"] == order and result["copy_threads"] is None and
                signature == (reference or signature), "order sweep geometry/operator mismatch")
        reference = signature
        observed = [(row["layer"], row["slot"], row["token"]) for row in result["packets"]]
        expected = [(layer, slot, 0) for layer in range(layers) for slot in range(batch)]
        expected.extend((layer, 0, token) for layer, token in decode_schedule(layers, prompt, steps, order))
        require(observed == expected, "incorrect Prefill or Decode packet sequence")
        times = json.loads((root / "summary.json").read_text())["decode"]
        count = times["pwrite_guest"]["count"]
        require(count == layers * steps, "incomplete Decode trace")
        means = [times[key]["total_seconds"] * 1e6 / count for key in ("pwrite_guest", "dma_device", "front_device")]
        print(f"{order:>14} {count:9} {times['front_device']['count']:8}" + "".join(f" {value:9.1f}" for value in means))


def compare_gap(roots):
    reference = None
    print("Decode 均值(us)：设定间隔(ms)   包/片段   实际空档   pwrite   准入/片   DMA/片   收到至消费/片   前台/包")
    for index, root in enumerate(roots):
        result = json.loads((root / "result.json").read_text())
        gap = result.get("decode_gap_ms", 0)
        signature = tuple(result[key] for key in ("layers", "batch", "prompt", "steps"))
        require(result["order"] == "step-major" and result["copy_threads"] is None and signature[0] == 40
                and signature == (reference or signature) and (gap == 0 if index == 0 else gap > 0),
                "expected matching unpaced/paced 40-layer step-major runs")
        reference = signature
        times = json.loads((root / "summary.json").read_text())["decode"]
        with (root / "trace" / "guest.trace").open() as source:
            calls = sorted(parse_guest(source), key=lambda call: call["enter"])
        require(len(calls) == len(result["packets"]) + 1, "unmatched pwrite calls")
        decode = []
        for sample, call in zip(result["packets"], calls[:-1], strict=True):
            if sample["token"]:
                require(sample["start"] - 1000 <= call["enter"] <= call["exit"] <= sample["returned"] + 1000,
                        "Decode syscall outside its packet interval")
                decode.append(call)
        idle = [current["enter"] - previous["exit"] for previous, current in zip(decode, decode[1:])]
        require(len(decode) == signature[0] * signature[3] == times["pwrite_guest"]["count"]
                and min(idle) >= 0, "invalid Decode gaps")
        events = defaultdict(dict)
        for row in json_lines(root / "fdm-slots.jsonl"):
            if row["session"] == result["statistics"]["session_id"]:
                events[row["command_id"]][row["event"]] = row
        waits, residence = [], []
        for command in events.values():
            received = command["received"]
            if received["operation"] == 1 and received["token_first"]:
                queued, granted, consumed = (command[key]["ns"] for key in ("queued", "granted", "consumed"))
                require(queued <= granted <= received["ns"] <= consumed, "invalid Decode slot timestamps")
                waits.append(granted - queued)
                residence.append(consumed - received["ns"])
        require(len(waits) == times["dma_device"]["count"] == times["front_device"]["count"], "incomplete slot trace")
        print(f"{gap:15} {len(decode):5}/{len(waits):<5} {summarize(idle)['average_us']:9.1f}"
              f" {times['pwrite_guest']['average_us']:8.1f} {summarize(waits)['average_us']:9.1f}"
              f" {times['dma_device']['average_us']:8.1f} {summarize(residence)['average_us']:13.1f}"
              f" {times['front_device']['total_seconds'] * 1e6 / len(decode):9.1f}")
    print("实际空档=前一 Decode pwrite 返回至下一次进入（Guest，含下一包准备）；设备区间单独比较。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["write", "report", "compare", "compare-order", "compare-gap"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("additional", nargs="*", type=Path)
    parser.add_argument("--copy-threads", type=int, choices=(0, 1, 2, 4))
    parser.add_argument("--order", choices=("layer-major", "step-major"))
    parser.add_argument("--decode-gap-ms", type=int, default=0)
    parser.add_argument("--refresh-probe", action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if args.action == "write":
        write(args.directory, args.batch, args.prompt, args.steps, args.copy_threads, args.order, args.decode_gap_ms,
              args.refresh_probe)
    elif args.action == "compare-gap":
        compare_gap([args.directory, *args.additional])
    elif args.action == "compare-order":
        compare_order([args.directory, *args.additional])
    elif args.action == "compare":
        compare([args.directory, *args.additional])
    else:
        report(args.directory)
