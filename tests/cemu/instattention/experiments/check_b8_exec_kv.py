"""Compare KV prefix consumption and actual waits with device EXEC arrival over D16."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import median


def events(folder, name):
    with (folder / name).open() as stream:
        for line in stream:
            yield json.loads(line)


def actual_waits(timeline):
    fields = ("waited_q", "waited_kv")
    if not any(field in row for row in timeline for field in fields):
        return "旧 trace 没有实际等待标志，不能统计"
    counts = Counter()
    for row in timeline:
        if not all(type(row.get(field)) is bool for field in fields):
            raise ValueError("Incomplete EXEC wait flags in device timeline")
        counts[row["waited_q"], row["waited_kv"]] += 1
    neither = counts[False, False]
    return (f"都没等={neither}，只等 Q={counts[True, False]}，只等 KV={counts[False, True]}，"
            f"两者都等={counts[True, True]}；至少等一个={len(timeline) - neither}/{len(timeline)}")


def attributed_waits(timeline):
    fields = ("kv_lock_aggregate_ns", "kv_lock_writeback_ns", "kv_prefix_to_ready_ns")
    if not any(key in row for row in timeline for key in fields):
        return None
    totals = Counter()
    for row in timeline:
        values = [row.get(key) for key in (*fields, "kv_lock_virtual_ns", "kv_wait_virtual_ns")]
        if not all(type(value) is int and value >= 0 for value in values):
            raise ValueError("Incomplete KV owner timing")
        aggregate, writeback, prefix, lock, wait = values
        waited = row.get("waited_kv")
        if (type(waited) is not bool or aggregate + writeback > lock or prefix > wait or
                (not waited and (wait or prefix))):
            raise ValueError("Inconsistent KV owner timing")
        totals.update(kv_count=int(waited or aggregate > 0), kv_ns=aggregate + prefix,
                      aggregate_ns=aggregate, aggregate_count=int(aggregate > 0),
                      writeback_ns=writeback, writeback_count=int(writeback > 0),
                      other_ns=lock-aggregate-writeback, prefix_ns=prefix)
    return totals


def report(folder, mode):
    adapter = folder / "adapter.json"
    batch_size = json.loads(adapter.read_text())["fixed_batch_size"] if adapter.is_file() else 8
    assert batch_size > 0
    runtime = folder / "runtime.json"
    config = json.loads(runtime.read_text()) if runtime.is_file() else {}
    layers = config.get("model", {}).get("num_layers", 32)
    prompt = config.get("workload", {}).get("prompt_length", 1024)
    assert layers > 0 and prompt > 0
    policy = {"sync": 1, "async": 2}[mode]
    addresses = {}
    consumed = {}
    sessions = set()
    for row in events(folder, "fdm-slots.jsonl"):
        sessions.add((row["controller"], row["session"], row["generation"]))
        assert not row["failed"] and row["completion_policy"] == policy
        command = row["command_id"]
        if row["event"] == "received" and row["operation"] == 1:
            first = row["token_first"]
            assert row["token_count"] == (prompt if first == 0 else 1)
            assert command not in addresses
            addresses[command] = [(row["layer"], slot, token) for slot, token in
                                  row.get("decode_rows", [(row["batch"], first)])]
        if row["event"] == "consumed":
            assert command not in consumed
            consumed[command] = row["ns"]
    assert len(sessions) == 1 and addresses.keys() <= consumed.keys()
    last = defaultdict(int)
    for command, touched in addresses.items():
        for address in touched:
            last[address] = max(last[address], consumed[command])
    assert last.keys() == set(product(range(layers), range(batch_size), [0, *range(prompt, prompt + 16)]))
    entries = sorted((row["virtual"] for row in events(folder, "fdm-io-device.jsonl")
                      if row["virtual"]["exec_enter"] and row["status"] == 0),
                     key=lambda entry: entry["sq_seen"])
    timeline = sorted((row for row in events(folder, "device-timeline.jsonl")
                       if row["event"] == "complete" and row["success"]),
                      key=lambda row: row["started"]["virtual_ns"])
    assert len(entries) == len(timeline) == layers * 16
    if all(entry.get("exec_admitted") for entry in entries):
        for start, end in (("sq_seen", "exec_enter"), ("exec_enter", "exec_admitted"),
                           ("exec_admitted", "exec_started")):
            elapsed = sorted((entry[end] - entry[start]) / 1e3 for entry in entries)
            assert elapsed[0] >= 0
            print(f"{mode}: {start} → {end}（设备虚拟时间）: "
                  f"P50={median(elapsed):.2f} us, P95={elapsed[(95 * len(elapsed) - 1) // 100]:.2f} us")
    assert {(row["layer"], row["tokens"]) for row in timeline} == set(product(range(layers), range(prompt + 1, prompt + 17)))
    first_exec = entries[0]["sq_seen"]
    prefill_commands = [consumed[command] for command, touched in addresses.items()
                        if touched[0][2] == 0]
    print(f"{mode}: 首个 Decode EXEC 到达 SQ 时，全模型 Prefill 尚未 consumed 的片段="
          f"{sum(end > first_exec for end in prefill_commands)}/{len(prefill_commands)}；"
          f"最后一个 Prefill consumed 相对该 EXEC 到达={(max(prefill_commands) - first_exec) / 1e6:+.3f} ms")
    arrival, worker = [], []
    late_prefill_sq = late_prefill_worker = late_decode_worker = 0
    prefill_overlap_ns = 0
    for index, (entry, row) in enumerate(zip(entries, timeline)):
        # 只对本实验的串行整批 EXEC 按顺序配对；重叠或混入其他会话时不猜测。
        assert not index or entries[index - 1]["cq_end"] < entry["sq_seen"]
        assert entry["sq_seen"] <= row["admitted"]["virtual_ns"] <= row["started"]["virtual_ns"] <= entry["cq_end"]
        prefill_end = max(last[row["layer"], batch, 0] for batch in range(batch_size))
        decode_end = max(last[row["layer"], batch, first] for batch in range(batch_size)
                         for first in range(prompt, row["tokens"]))
        ready = max(prefill_end, decode_end)
        late_prefill_sq += prefill_end > entry["sq_seen"]
        late_prefill_worker += prefill_end > entry["exec_started"]
        late_decode_worker += decode_end > entry["exec_started"]
        prefill_overlap_ns += max(0, prefill_end - entry["exec_started"])
        arrival.append((entry["sq_seen"] - ready) / 1e3)
        worker.append((entry["exec_started"] - ready) / 1e3)
    print(f"{mode}: EXEC={len(entries)}; KV 未在 SQ 看到 EXEC 前消费完={sum(gap < 0 for gap in arrival)}; "
          f"未在 worker 开始前消费完={sum(gap < 0 for gap in worker)}; "
          f"SQ 看到 EXEC 减 KV consumed (us): min={min(arrival):.1f} median={median(arrival):.1f}. "
          "负值是时段重叠，不等于实际阻塞。")
    print(f"本层 Prefill 前缀未消费完：SQ 到达时={late_prefill_sq}，worker 开始时={late_prefill_worker}；"
          f"worker 开始后到本层 Prefill consumed 的正差累计={prefill_overlap_ns / 1e6:.3f} ms；"
          f"worker 开始时本层 Decode 前缀未消费完={late_decode_worker}（两类可重叠）")
    print(f"{mode}: EXEC 实际等待：{actual_waits(timeline)}")
    owners = attributed_waits(timeline)
    if owners is not None:
        print(f"{mode}: 按持锁者归因的 KV 等待：{owners['kv_count']}/{len(timeline)} 次 EXEC，"
              f"累计 {owners['kv_ns']/1e6:.3f} ms（聚合持锁 {owners['aggregate_ns']/1e6:.3f} ms，"
              f"{owners['aggregate_count']} 次；显式等前缀至发布 {owners['prefix_ns']/1e6:.3f} ms）")
        print(f"首次拿锁不计入 KV 的部分：写回持锁 {owners['writeback_ns']/1e6:.3f} ms，"
              f"{owners['writeback_count']} 次；其他/调度 {owners['other_ns']/1e6:.3f} ms")
    if any("kv_lock_virtual_ns" in row for row in timeline):
        locks = [row.get("kv_lock_virtual_ns") for row in timeline]
        if not all(type(duration) is int and duration >= 0 for duration in locks):
            raise ValueError("Missing or invalid worker KV lock duration")
        print(f"{mode}: worker 首次获取 KV 元数据锁（含无竞争加锁，设备虚拟时间）："
              f"P50={median(locks)/1e3:.1f} us，P95={sorted(locks)[(95*len(locks)-1)//100]/1e3:.1f} us，"
              f"累计={sum(locks)/1e6:.3f} ms；不计入 KV 前缀等待")
    if any("kv_wait_virtual_ns" in row for row in timeline):
        waits = []
        for row in timeline:
            duration = row.get("kv_wait_virtual_ns")
            if type(duration) is not int or duration < 0 or (duration and not row["waited_kv"]):
                raise ValueError("Missing or inconsistent KV wait duration")
            if row["waited_kv"]:
                waits.append(duration)
        window = entries[-1]["cq_end"] - first_exec
        p95 = f"{sorted(waits)[(95 * len(waits) - 1) // 100] / 1e3:.1f} us" if waits else "N/A"
        print(f"{mode}: B{batch_size} KV 实际等待（设备虚拟时间）：累计={sum(waits)/1e6:.3f} ms，"
              f"发生等待的 EXEC 的 P95={p95}，占首个 EXEC SQ 至末个 CQ 窗口={sum(waits)/window:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("sync", "async"))
    args = parser.parse_args()
    report(args.folder, args.mode)
