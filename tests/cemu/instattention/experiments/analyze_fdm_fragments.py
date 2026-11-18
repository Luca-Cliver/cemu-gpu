"""Analyze command-scoped input occupancy, not original application packets."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def peak_overlap(intervals):
    events = []
    for start, end in intervals:
        if end > start:
            events.extend(((start, 1), (end, -1)))
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return peak


def analyze(path, latest_session=False):
    commands = {}
    with Path(path).open() as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("version") != 2 or row.get("protocol") != "fragment":
                continue
            if row.get("clock") != "device_virtual_ns":
                raise ValueError("Unsupported fragment trace clock")
            key = tuple(row[name] for name in ("controller", "session", "generation", "transfer_id"))
            command = commands.setdefault(key, {"events": {}, "slot": None,
                "policy": row["completion_policy"], "slots": row["slots"]})
            event = row["event"]
            if event not in ("queued", "granted", "received", "ready", "consume_begin", "consumed", "completed", "failed"):
                raise ValueError(f"Unknown fragment event: {event}")
            if event in command["events"]:
                raise ValueError(f"Duplicate fragment event: {key}, {event}")
            command["events"][event] = row["ns"]
            if event == "granted":
                if not 0 <= row["slot"] < row["slots"]:
                    raise ValueError(f"Invalid fragment slot: {key}")
                command["slot"] = row["slot"]
            if event == "received":
                if row["bytes"] < 512 or not 0 <= row["payload_bytes"] <= row["bytes"] - 512:
                    raise ValueError(f"Invalid fragment length: {key}")
                command.update(bytes=row["bytes"], payload_bytes=row["payload_bytes"], operation=row["operation"])
    if not commands:
        raise ValueError("No fragment slot records; enable CEMU_FDM_SLOT_TRACE on the host")
    if latest_session:
        session = next(reversed(commands))[:3]
        commands = {key: value for key, value in commands.items() if key[:3] == session}
    issues, completed = [], []
    occupancy, sessions = defaultdict(list), defaultdict(list)
    for key, command in commands.items():
        events = command["events"]
        required = ["queued", "granted", "received", "ready", "consumed", "completed"]
        if command.get("operation") == 1:
            required.insert(4, "consume_begin")
        missing = [event for event in required if event not in events]
        if missing or "failed" in events:
            issues.append({"command": list(key), "missing": missing, "failed": "failed" in events})
            continue
        # 同步 CQ 可以早于聚合；不能把它强塞到单调的槽生命周期末尾。
        ordered = [events[event] for event in required if event != "completed"]
        completion_floor = events["consumed"] if command["policy"] == 2 or command["operation"] == 2 else events["received"]
        if ordered != sorted(ordered) or events["completed"] < completion_floor:
            raise ValueError(f"Invalid fragment completion/lifecycle ordering: {key}")
        occupied = (events["granted"], events["consumed"])
        occupancy[key[:3] + (command["slot"],)].append(occupied)
        sessions[key[:3]].append(command)
        completed.append(command)
    for key, spans in occupancy.items():
        spans.sort()
        if any(following[0] < previous[1] for previous, following in zip(spans, spans[1:])):
            raise ValueError(f"Slot overwritten before consumption: {key}")
    sizes = Counter(command["bytes"] for command in completed if command["operation"] == 1)
    session_rows = []
    for key, rows in sessions.items():
        session_rows.append(dict(controller=key[0], session=key[1], generation=key[2],
            peak_occupied=peak_overlap((row["events"]["granted"], row["events"]["consumed"]) for row in rows),
            peak_waiting=peak_overlap((row["events"]["queued"], row["events"]["granted"]) for row in rows),
            admission_wait_sum_ms=sum(row["events"]["granted"] - row["events"]["queued"] for row in rows) / 1e6,
            slot_owned_sum_ms=sum(row["events"]["consumed"] - row["events"]["granted"] for row in rows) / 1e6))
    return dict(version=1, protocol="fragment", id_scope="device-local diagnostic command; not a wire packet ID",
        clock="device_virtual_ns", commands=len(commands), complete_commands=len(completed), issues=issues,
        append_commands=sum(sizes.values()), drain_commands=sum(row["operation"] == 2 for row in completed),
        append_wire_MiB=sum(size * count for size, count in sizes.items()) / 2**20,
        append_payload_MiB=sum(row["payload_bytes"] for row in completed if row["operation"] == 1) / 2**20,
        append_header_KiB=0.5 * sum(sizes.values()),
        append_padding_KiB=sum(row["bytes"] - 512 - row["payload_bytes"] for row in completed if row["operation"] == 1) / 1024,
        size_histogram=[dict(bytes=size, KiB=size / 1024, commands=count) for size, count in sorted(sizes.items())],
        sessions=session_rows, note="Stage sums may overlap; not software-stack attribution. Wire bytes include headers/padding.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--latest-session", action="store_true")
    args = parser.parse_args()
    report = analyze(args.trace, args.latest_session)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.require_complete and report["issues"]:
        raise SystemExit("Incomplete or failed fragment lifecycles")


if __name__ == "__main__":
    main()
