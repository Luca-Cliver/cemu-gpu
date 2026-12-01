"""Attribute synchronous Prefill intervals with backlog, a free input slot and no PRP DMA."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def records(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def analyze(folder, ingress=None, session=None):
    events = defaultdict(Counter)

    def interval(name, start, end):
        if not 0 < start <= end:
            raise ValueError(f"Invalid {name} interval: {start}..{end}")
        events[start][name] += 1
        events[end][name] -= 1

    commands = defaultdict(dict)
    sessions = set()
    for row in records(folder / "fdm-slots.jsonl"):
        if session is not None and session != row["session"]:
            continue
        if row.get("bank_entries"):
            raise ValueError("One-fragment slot idle accounting is not valid for packed banks; use analyze_fdm_fragments")
        sessions.add(row["session"])
        if row["clock"] != "device_virtual_ns" or row["failed"] or row["completion_policy"] != 1:
            raise ValueError("Expected successful synchronous fragments on the device virtual clock")
        cmd = commands[row["controller"], row["generation"], row["command_id"]]
        if row["event"] in cmd:
            raise ValueError("Duplicate slot event")
        cmd[row["event"]] = row
    if len(sessions) != 1:
        raise ValueError("Select one recorded session with --session")
    session = sessions.pop()
    slots = {cmd["queued"]["slots"] for cmd in commands.values()}
    if len(slots) != 1:
        raise ValueError("Inconsistent slot count")
    capacity = slots.pop()
    grants, consumed = [], []
    for cmd in commands.values():
        grant, consume = cmd["granted"]["ns"], cmd["consumed"]["ns"]
        interval("owned", grant, consume)
        received = cmd["received"]
        if received["operation"] == 1:
            consumed.append(consume)
            interval("aggregate", cmd["consume_begin"]["ns"], consume)
            if received["token_first"] == 0:
                interval("waiting", cmd["queued"]["ns"], grant)
                grants.append((grant, received["ns"]))
    dma = []
    for row in records(folder / "fdm-io-device.jsonl"):
        if (row["session"], row["source"], row["input"], row["operation"], row["token_first"]
                ) == (session, "device", True, 1, 0):
            stamps = row["virtual"]
            dma.append((stamps["dma_begin"], stamps["dma_end"]))
    if not grants or len(grants) != len(dma):
        raise ValueError("Incomplete Prefill DMA trace")
    for (grant, received), (begin, end) in zip(sorted(grants), sorted(dma)):
        if not grant <= begin <= end <= received:
            raise ValueError("DMA outside granted..received")
        interval("dma", begin, end)

    stages = set()
    if ingress is not None:
        poll_spans = []
        with ingress.open() as source:
            for row in csv.reader(source):
                identity, source_name, enter, rx, meta, acquired, end = row
                if int(identity) != session:
                    continue
                enter, rx, meta, acquired, end = map(int, (enter, rx, meta, acquired, end))
                if source_name not in ("poll", "claim") or not (rx or meta):
                    raise ValueError(f"Invalid ingress trace: {row}")
                if source_name == "poll":
                    poll_spans.append((acquired, end))
                points = [("before_mutex", enter)]
                if rx:
                    points.append(("rx_lock", rx))
                if meta:
                    points.append(("metadata_lock", meta))
                points.append(("queue_work", acquired))
                for (name, start), stop in zip(points, [stamp for _, stamp in points[1:]] + [end]):
                    label = f"{source_name}.{name}"
                    stages.add(label)
                    interval(label, start, stop)
        # 每次 grant 一定在 poll 的扫描区间内；不能把截断或错轮的日志当作“没进 poller”。
        poll_spans.sort()
        index = 0
        for grant, _ in sorted(grants):
            while index < len(poll_spans) and poll_spans[index][1] < grant:
                index += 1
            if index == len(poll_spans) or poll_spans[index][0] > grant:
                raise ValueError("Missing poll span for a Prefill grant")

    active, breakdown = Counter(), Counter()
    total = aggregate = 0
    previous = None
    idle_start = None
    long_gaps = []
    for stamp, changes in sorted(events.items()):
        if idle_start is not None:
            duration = stamp - previous
            total += duration
            if active["aggregate"]:
                aggregate += duration
            if ingress is not None:
                labels = [label for label in stages if active[label]]
                if len(labels) > 1:
                    raise ValueError("Ingress spans overlap within this session")
                breakdown[labels[0] if labels else "outside_recorded_claim_poll"] += duration
        active.update(changes)
        if active["waiting"] and active["owned"] < capacity and not active["dma"]:
            if idle_start is None:
                idle_start = stamp
        elif idle_start is not None:
            if stamp - idle_start >= 500_000:
                long_gaps.append((idle_start, stamp))
            idle_start = None
        previous = stamp
    consumed.sort()
    near_release = 0
    for start, end in long_gaps:
        index = bisect_right(consumed, end)
        if index and start <= consumed[index - 1] and end - consumed[index - 1] <= 100_000:
            near_release += 1
    return dict(session=session, fragments=len(grants), idle_ns=total,
                overlapping_aggregate_ns=aggregate, gaps_ge_500us=len(long_gaps),
                long_gap_ns=sum(end - start for start, end in long_gaps),
                long_gaps_ending_within_100us_of_consume=near_release,
                breakdown_ns=dict(breakdown))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ingress", type=Path, help="Host guest-logs/fdm-ingress.csv after QEMU exits")
    parser.add_argument("--session", type=int)
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.ingress, args.session), indent=2))
