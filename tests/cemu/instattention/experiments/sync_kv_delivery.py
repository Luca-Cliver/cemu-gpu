"""vLLM B8 synchronous KV delivery: Guest start to last validated input DMA."""

import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from pwrite_stack_trace import interval_size, json_lines, parse_guest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fragment_groups(events, session):
    commands = defaultdict(dict)
    for row in events:
        if row["session"] != session:
            continue
        require(row["clock"] == "device_virtual_ns" and row["completion_policy"] == 1
                and not row["failed"], "not a successful RECEIVED-policy trace")
        key = row["controller"], row["generation"], row["command_id"]
        command = commands[key]
        require(row["event"] not in command, f"duplicate slot event {key}")
        command[row["event"]] = row
    groups = defaultdict(list)
    for command in commands.values():
        rx = command["received"]
        if rx["operation"] == 1:
            queue, end = command["queued"]["ns"], command["completed"]["ns"]
            require(queue <= rx["ns"] <= end, "noncausal device stamps")
            groups[rx["layer"], rx["batch"], rx["token_first"]].append(
                (queue, rx["ns"], end, rx["payload_bytes"], rx["token_count"]))
    return groups


def receipt_bounds(enter, exit_ns, fragments):
    # 不跨时钟减绝对时间。同步 syscall 包住整组命令，用两端因果关系夹住最后一次接收。
    received = max(rx for _, rx, _, _, _ in fragments)
    span = received - min(start for start, _, _, _, _ in fragments)
    tail = max(end for _, _, end, _, _ in fragments) - received
    low, high = enter - 1000 + span, exit_ns + 1000 - tail
    require(low <= high, "device spans exceed enclosing syscall; check clocks/association")
    return low, high, span


def analyze(root, require_ready):
    trace = root / "trace"
    capture = json.loads((trace / "capture.json").read_text())
    require(capture["command_exit"] == 0 and capture["trace_clock"] == "mono" and
            capture["clocksource_before"] == capture["clocksource_after"] == "hpet" and
            not capture["lost_events"] and not capture["reader_errors"], "invalid Guest capture")
    profile = json.loads((trace / "phase-intervals.json").read_text())
    require(not profile["dropped"] and profile["clocksource"] == "hpet" and
            "CLOCK_MONOTONIC" in profile["clock"], "invalid worker intervals")
    layers = defaultdict(lambda: defaultdict(list))
    for row in profile["intervals"]:
        if row.get("request"):
            layers[row["request"]["id"]][row["name"]].append(row)
    packets = json_lines(trace / "packets.jsonl")
    require(packets and len({p["session"] for p in packets}) == 1 and
            all(p["success"] and p["completion_boundary"] == "write_return" for p in packets),
            "expected one successful synchronous session")
    devices = fragment_groups(json_lines(root / "fdm-slots.jsonl"), packets[0]["session"])
    with (trace / "guest.trace").open() as source:
        calls = sorted(parse_guest(source), key=lambda call: call["enter"])
    packets.sort(key=lambda packet: packet["start_ns"])
    require(len(calls) == len(packets), "unmatched KV-file syscalls/application writes")
    ranks = defaultdict(int)
    expected_packets = {}
    samples = []
    for call, packet in zip(calls, packets):
        require(call["returned"] == call["bytes"] == packet["bytes"] and
                call["tid"] == packet["tid"] and packet["start_ns"] - 1000 <= call["enter"]
                <= call["exit"] <= packet["end_ns"] + 1000, "unmatched synchronous pwrite")
        phase = packet["phase"]
        if phase == "drain":
            continue
        ctx = packet["request"]
        require(len(ctx["rows"]) == 8, "expected B8 worker batch")
        identity = ctx["id"]
        rank = ranks[identity]
        ranks[identity] += 1
        request = ctx["rows"][rank]
        coords = ctx["layer"], request["slot"], request["start"]
        if "batch" in packet:
            require(coords == (packet["layer"], packet["batch"], packet["token_first"]),
                    "application packet coordinates disagree with worker")
        fragments = devices.pop(coords)
        size = sum(fragment[3] for fragment in fragments)
        require(size == packet.get("payload_bytes", packet["bytes"] - 512) and
                all(fragment[4] == request["count"] for fragment in fragments),
                "incomplete device payload")
        intervals = layers[identity]

        def interval(name, count=1, index=0):
            rows = intervals[phase + "." + name]
            require(len(rows) == count, f"unexpected interval count: {identity}/{name}")
            return rows[index]

        batch = 1 if ctx.get("grouped_decode") else len(ctx["rows"])
        expected_packets[identity] = batch
        gpu_pack = bool(intervals.get(phase + ".pack_and_d2h_enqueue_wall"))
        enqueue = interval("pack_and_d2h_enqueue_wall" if gpu_pack else "d2h_enqueue_wall")["start_ns"]
        observed = bool(intervals.get(phase + ".kv_ready_observed"))
        require(observed or not require_ready, "missing GPU readiness observation")
        start = interval("kv_ready_observed")["end_ns"] if observed else enqueue
        cpu = interval("d2h_wait_wall")["end_ns"]
        pack = interval("append_wall" if gpu_pack else "kv_payload_pack_wall", batch, rank)["start_ns"]
        require(start <= enqueue <= cpu <= pack <= packet["start_ns"], "noncausal worker intervals")
        enter = max(packet["start_ns"], call["enter"])
        low, high, device_span = receipt_bounds(call["enter"], call["exit"], fragments)
        low, high = max(low, enter), min(high, packet["end_ns"])
        require(low <= high, "no feasible device-receive boundary")
        samples.append(dict(phase=phase, layer=coords[0], slot=coords[1], token=coords[2],
            rank=rank+1, batch=batch, bytes=size, fragments=len(fragments), observed=observed, gpu_pack=gpu_pack,
            start_ns=start, rx_low_ns=low, rx_high_ns=high, pre_copy_ns=enqueue-start,
            d2h_until_observed_ns=cpu-enqueue, before_own_pack_ns=pack-cpu,
            pack_to_binding_ns=packet["start_ns"]-pack, binding_to_syscall_ns=enter-packet["start_ns"],
            syscall_to_rx_ns=[low-enter, high-enter], device_queue_to_rx_ns=device_span,
            syscall_ns=call["exit"]-call["enter"],
            device_covered_ns=interval_size((queue, end) for queue, _, end, _, _ in fragments),
            session=packet["session"], total_ns=[low-start, high-start]))
    result = json.loads((root / "result.json").read_text())
    stats = result["drain"][0]["statistics"]
    require(not devices and len(samples) == stats["client_append_commands"] and
            sum(row["fragments"] for row in samples) == stats["device_fragment_commands"] and
            ranks == expected_packets and
            all(count in (1, 8) for count in ranks.values()), "incomplete B8 run")
    return samples, result["timing"]["phases"]


def report(samples, phases):
    observed = {row["observed"] for row in samples}
    require(len(observed) == 1, "mixed delivery start boundaries")
    print("起点：" + ("Host 观察到 GPU K/V ready" if True in observed else
                       "开始准备 D2H（代理起点，不是 GPU ready）"))
    print("终点：最后一片 received（已 DMA 并校验，不等模型 deadline、聚合、CQE 或 NAND）")
    for phase in ("prefill", "decode"):
        rows = [row for row in samples if row["phase"] == phase]
        last = [row for row in rows if row["rank"] == row["batch"]]
        duration = phases[phase]["seconds"] * 1e9
        ordered = sorted(last, key=lambda row: row["start_ns"])
        require(all(a["rx_high_ns"] <= b["start_ns"] for a, b in zip(ordered, ordered[1:])),
                "overlapping layer windows; cannot sum for phase share")
        layer_sums = [sum(row["total_ns"][side] for row in last) for side in (0, 1)]
        print(f"\n{phase}: {len(rows)} APPEND, {len(last)} 层次调用；层交付窗口合计 "
              f"{layer_sums[0]/1e9:.4f}–{layer_sums[1]/1e9:.4f} s，占阶段 "
              f"{100*layer_sums[0]/duration:.2f}–{100*layer_sums[1]/duration:.2f}%（非纯栈时间）")
        for label, group in (("所有包", rows), ("同层首包", [r for r in rows if r["rank"] == 1]),
                             ("同层末包", last)):
            sides = [sorted(row["total_ns"][side] / 1e6 for row in group) for side in (0, 1)]
            for name, fn in (("mean", mean), ("P50", median), ("P95", lambda v: v[ceil(.95*len(v))-1])):
                print(f"  {label} {name}: {fn(sides[0]):.3f}–{fn(sides[1]):.3f} ms")
        gpu_pack = all(row["gpu_pack"] for row in rows)
        for key, label in (("pre_copy_ns", "ready 观察→开始准备 D2H"),
                           ("d2h_until_observed_ns", "GPU 整序入队→Host 确认 payload 就绪" if gpu_pack else
                            "D2H 入队→Host 确认 staging 就绪"),
                           ("before_own_pack_ns", "payload 就绪→本包 APPEND（含前序 batch 等待）" if gpu_pack else
                            "staging 就绪→本包开始组包（含前序 batch 等待）"),
                           ("pack_to_binding_ns", "本包 APPEND 开始→调用 C++（不含 GPU 整序）" if gpu_pack else
                            "本包布局转换、组包→调用 C++"),
                           ("binding_to_syscall_ns", "C++ 调用→pwrite 入口"),
                           ("syscall_to_rx_ns", "pwrite 入口→设备收到最后一个片段")):
            if key == "pre_copy_ns" and False in observed:
                continue
            # 百分比用同一批包的累计量；最后一个不确定段用与其配对的总时长。
            amounts = [sum((row[key][side] if isinstance(row[key], list) else row[key]) for row in rows)
                       for side in (0, 1)]
            totals = [sum(row["total_ns"][side] for row in rows) for side in (0, 1)]
            shares = sorted(100 * amounts[side] / totals[side] for side in (0, 1))
            print(f"  {label}: 均值 {amounts[0]/len(rows)/1000:.1f}–{amounts[1]/len(rows)/1000:.1f} us,"
                  f" 请求延迟占比 {shares[0]:.1f}–{shares[1]:.1f}%")


def prefill_costs(root, samples):
    rows = [row for row in samples if row["phase"] == "prefill"]
    require(rows and all(row["token"] == 0 for row in rows) and
            not any(row["token"] == 0 for row in samples if row["phase"] == "decode"),
            "expected unchunked prefill followed by positive decode positions")
    fragments = sum(row["fragments"] for row in rows)
    payload = sum(row["bytes"] for row in rows)
    dma_ns = wire_bytes = commands = 0
    for event in json_lines(root / "fdm-io-device.jsonl"):
        if (event["session"], event["source"], event["input"], event["operation"],
            event["token_first"]) != (rows[0]["session"], "device", True, 1, 0):
            continue
        stamps = event["virtual"]
        require(event["status"] == 0 and 0 < stamps["dma_begin"] <= stamps["dma_end"],
                "missing or invalid prefill DMA interval")
        commands += 1
        wire_bytes += event["bytes"]
        dma_ns += stamps["dma_end"] - stamps["dma_begin"]
    require(commands == fragments and wire_bytes >= payload + commands * 512 and dma_ns > 0,
            "incomplete prefill DMA coverage")
    timing = json.loads((root / "result.json").read_text())["timing"]
    syscall = sum(row["syscall_ns"] for row in rows)
    outside = syscall - sum(row["device_covered_ns"] for row in rows)
    phase = timing["phases"]["prefill"]["seconds"]
    print(f"Prefill: {len(rows)} APPEND, {commands} fragments, {payload / 2**20:.3f} MiB KV")
    cuda = timing["cuda_diagnostics"]
    if all(row["gpu_pack"] for row in rows):
        packing_costs = [
            ("GPU pack (CUDA stream)", payload, cuda["prefill.gpu_payload_pack.cuda_stream"]["total_ns"]),
            ("D2H into packet (CUDA stream)", payload, cuda["prefill.packet_d2h.cuda_stream"]["total_ns"])]
    else:
        packing_costs = [
            ("GPU D2H (CUDA stream)", payload, cuda["prefill.d2h.cuda_stream"]["total_ns"]),
            ("CPU pack (Guest)", payload, timing["metrics"]["prefill.kv_payload_pack_wall"]["total_ns"])]
    for name, size, duration in (
        *packing_costs,
        ("PRP DMA only (device virtual, wire bytes)", wire_bytes, dma_ns),
        ("pwrite entry to return (Guest)", payload, syscall),
    ):
        require(duration > 0, f"missing {name} time")
        print(f"  {name}: {duration / 1e9:.6f} s, {size / 2**30 / (duration / 1e9):.3f} GiB/s")
    print(f"  pwrite outside device queued..completed: {outside / 1e9:.6f} s, "
          f"{100 * outside / syscall:.2f}% of pwrite, {100 * outside / 1e9 / phase:.2f}% of Prefill "
          f"({outside / 1e6 / (payload / 2**30):.2f} ms/GiB KV, wall estimate, not CPU time)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--require-ready", action="store_true")
    parser.add_argument("--prefill-costs", action="store_true")
    parser.add_argument("--samples", type=Path, help="optional per-APPEND JSONL")
    args = parser.parse_args()
    samples, phases = analyze(args.run, args.require_ready)
    report(samples, phases)
    if args.prefill_costs:
        prefill_costs(args.run, samples)
    if args.samples:
        with args.samples.open("w") as output:
            for sample in samples:
                print(json.dumps(sample), file=output)
