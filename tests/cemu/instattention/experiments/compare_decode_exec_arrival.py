"""Paired B16/P1024/D16 comparison for one async KV fragment per Decode layer."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

from analyze_uring_trace import load
from check_b8_exec_kv import events


def exactly_one(items, label):
    if len(items) != 1:
        raise ValueError(f"{label}: expected one match, got {len(items)}")
    return items[0]


def collect(folder, boundaries=None):
    slots = defaultdict(dict)
    identities = set()
    for row in events(folder, "fdm-slots.jsonl"):
        if row["failed"] or row["completion_policy"] != 2 or row["clock"] != "device_virtual_ns":
            raise ValueError("Expected a successful async slot trace on the device virtual clock")
        identities.add((row["controller"], row["session"], row["generation"]))
        slots[row["command_id"]][row["event"]] = row
    controller, session, _ = exactly_one(list(identities), folder)
    inputs = defaultdict(list)
    execs = []
    for row in events(folder, "fdm-io-device.jsonl"):
        if row["source"] != "device" or row["controller"] != controller:
            continue
        stamps = row["virtual"]
        if row["status"] != 0:
            raise ValueError("Failed device command in capture")
        if stamps["exec_enter"]:
            execs.append(stamps)
        if row["session"] == session and row["input"] and row["operation"] == 1 and row["token_first"]:
            inputs[row["token_first"], row["bytes"]].append(stamps)

    expected = set(product(range(40), range(1024, 1040)))
    fragments = {}
    last_prefill = 0
    used = set()
    for command, stages in slots.items():
        received = stages["received"]
        if received["operation"] != 1:
            continue
        token = received["token_first"]
        consumed = stages["consumed"]["ns"]
        if token == 0:
            last_prefill = max(last_prefill, consumed)
            continue
        key = received["layer"], token
        if key in fragments or received["token_count"] != 1 or sorted(received["decode_rows"]) != [
            [slot, token] for slot in range(16)
        ]:
            raise ValueError(f"{key}: not a single full B16 Decode fragment")
        granted = stages["granted"]["ns"]
        matches = [stamp for stamp in inputs[token, received["bytes"]]
                   if stamp["sq_seen"] <= stages["queued"]["ns"] <= granted <= stamp["dma_begin"]
                   <= stamp["dma_end"] <= received["ns"] <= consumed]
        stamp = exactly_one(matches, f"{key} command={command}")
        if id(stamp) in used:
            raise ValueError(f"{key}: DMA record already matched")
        used.add(id(stamp))
        fragments[key] = stamp["sq_seen"], consumed, stamp["cq_begin"]
    if fragments.keys() != expected or len(used) != sum(map(len, inputs.values())):
        raise ValueError("Incomplete or extra Decode fragments")

    complete = sorted((row for row in events(folder, "device-timeline.jsonl")
                       if row["event"] == "complete" and row["controller"] == controller and row["success"]),
                      key=lambda row: row["started"]["virtual_ns"])
    execs.sort(key=lambda stamps: stamps["sq_seen"])
    result = {}
    previous_cq = 0
    for stamps, row in zip(execs, complete, strict=True):
        arrival = stamps["sq_seen"]
        if not previous_cq < arrival <= stamps["exec_started"] <= row["started"]["virtual_ns"] <= stamps["cq_end"]:
            raise ValueError("Overlapping or unmatched EXEC; cannot pair by serial execution")
        key = layer, token = (row["layer"], row["tokens"] - 1)
        if key in result or key not in fragments:
            raise ValueError(f"{key}: duplicate or missing EXEC coordinate")
        start, end, kv_cq = fragments[key]
        if not last_prefill or max(last_prefill, fragments.get((layer, token - 1), (0, 0))[1]) > arrival:
            raise ValueError(f"{key}: earlier prefix not consumed by EXEC arrival")
        result[key] = (arrival - start, end - start, arrival - end)
        if boundaries is not None:
            boundaries[key] = (start, kv_cq, arrival, stamps["cq_begin"], previous_cq, session)
        previous_cq = stamps["cq_end"]
    if result.keys() != expected:
        raise ValueError("Missing EXEC coordinates")
    return result


def submit_bounds(commands):
    # 每层独立夹住时钟偏移；不假定两次开机、甚至相邻层的偏移相同。
    lower = max(submit - seen for submit, observed, seen, cq in commands)
    upper = min(observed - cq for submit, observed, seen, cq in commands)
    if lower > upper or any(not (submit <= observed and 0 < seen <= cq)
                            for submit, observed, seen, cq in commands):
        raise ValueError("No causal offset for this layer; check clock rate and request matching")
    return [(seen + lower - submit, seen + upper - submit)
            for submit, observed, seen, cq in commands]


def submission_times(folder, boundaries):
    if "[vllm-clock] final=hpet" not in (folder / "run.log").read_text():
        raise ValueError("Expected a run with validated Guest HPET")
    requests = [row for path in folder.glob("uring.*.jsonl") for row in load(path)]
    packets = sorted((row for row in events(folder, "application-packets.jsonl") if row["phase"] == "decode"),
                     key=lambda row: row["start_ns"])
    execs = sorted((row for row in requests if row["operation"] == "execute"), key=lambda row: row["submit_begin_ns"])
    if len(packets) != len(boundaries) or len({row["pid"] for row in execs}) != 1:
        raise ValueError("Expected one complete serial Decode capture")
    writes = defaultdict(list)
    for row in requests:
        if row["operation"] == "write" and row["payload_kind"] == "kv_append":
            writes[row["session"], row["packet_id"]].append(row)
    result = {}
    previous_observed = 0
    for packet, execute in zip(packets, execs, strict=True):
        key = packet["layer"], packet["token_first"]
        kv_sq, kv_cq, exec_sq, exec_cq, _, session = boundaries[key]
        write = exactly_one(writes[session, packet["packet_id"]], key)
        if (key in result or not packet["success"] or packet["completion_boundary"] != "submission"
                or packet["session"] != session or write["pid"] != execute["pid"]
                or write["bytes"] != packet["bytes"] or write["status"] != write["bytes"]
                or execute["exception"] or write["exception"] or execute["status"] != 0
                or not previous_observed < packet["start_ns"] <= write["submit_begin_ns"] <= write["submit_end_ns"]
                <= packet["end_ns"] <= execute["submit_begin_ns"]):
            raise ValueError(f"{key}: ambiguous or failed Guest submission")
        result[key] = submit_bounds([(write["submit_begin_ns"], write["cqe_ns"], kv_sq, kv_cq),
                                     (execute["submit_begin_ns"], execute["cqe_ns"], exec_sq, exec_cq)])
        previous_observed = execute["cqe_ns"]
    return result


def report_submission(paths, runs, stamps):
    old, new = stamps
    if list(old) != list(new):
        raise ValueError("Decode execution order differs between runs")
    keys = [key for key in old if old[key][4] and new[key][4]]
    recovered = [key for key in keys if runs[0][key][2] < 0 <= runs[1][key][2]]
    for label, group in (("全部", keys), ("未好→已好", recovered)):
        if not group:
            continue
        print(f"{label}（有前一 EXEC 的 {len(group)} 对），相对上一 EXEC 的设备 cq_end，配对平均 新−旧：")
        for index, name in ((0, "KV 到 SQ"), (2, "EXEC 到 SQ")):
            changes = [(new[key][index] - new[key][4]) - (old[key][index] - old[key][4]) for key in group]
            print(f"  {name}: {mean(changes)/1000:+.1f} us（负=相对提前，正=相对推迟）")
    times = [submission_times(path, bounds) for path, bounds in zip(paths, stamps)]
    print("从各自 io_uring_submit 开始到设备 sq_seen：配对平均耗时变化的可行范围（新−旧）")
    print("假设同层内 Guest HPET 与设备虚拟钟等速；跨 0 表示无法判方向，不是置信区间。")
    for label, group in (("全部", list(old)), ("未好→已好", [k for k in old if runs[0][k][2] < 0 <= runs[1][k][2]])):
        if not group:
            continue
        for index, name in enumerate(("KV", "EXEC")):
            pairs = [(times[0][key][index], times[1][key][index]) for key in group]
            low = mean(trial[0] - control[1] for control, trial in pairs)
            high = mean(trial[1] - control[0] for control, trial in pairs)
            print(f"  {label} {name} ({len(group)}): [{low/1000:+.1f}, {high/1000:+.1f}] us")


def report(before, after):
    print("设备虚拟时间，单位 us；差值为相同层、相同 token 的 新−旧，再统计")
    print("指标                         旧P50     新P50    配对ΔP50    配对Δ均值")
    for index, name in enumerate(("A: KV SQ → EXEC SQ", "B: KV SQ → consumed", "M: EXEC SQ − consumed")):
        old = [row[index] / 1000 for row in before.values()]
        new = [after[key][index] / 1000 for key in before]
        diff = [trial - control for trial, control in zip(new, old)]
        print(f"{name:25} {median(old):9.1f} {median(new):9.1f} {median(diff):10.1f} {mean(diff):11.1f}")
    recovered = [key for key in before if before[key][2] < 0 <= after[key][2]]
    reversed_keys = [key for key in before if after[key][2] < 0 <= before[key][2]]
    print(f"EXEC 到 SQ 时 KV 未 consumed：旧 {sum(v[2]<0 for v in before.values())}，"
          f"新 {sum(v[2]<0 for v in after.values())}；未好→已好 {len(recovered)}，已好→未好 {len(reversed_keys)}")
    if recovered:
        contributions = [mean((after[key][i] - before[key][i]) / 1000 for key in recovered) for i in (0, 1)]
        print("仅看未好→已好组，平均就绪余量改善来源（正值有助于改善）："
              f"EXEC 相对到达项 ΔA={contributions[0]:+.1f} us，KV 路径项 −ΔB={-contributions[1]:+.1f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--submission", action="store_true", help="attribute relative arrivals and bound submission delays")
    args = parser.parse_args()
    folders = (args.baseline, args.trial)
    stamps = [{}, {}]
    runs = [collect(path, bounds if args.submission else None) for path, bounds in zip(folders, stamps)]
    report(*runs)
    if args.submission:
        report_submission(folders, runs, stamps)
