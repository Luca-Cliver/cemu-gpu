import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


EVENTS = ("queued", "granted", "received", "ready", "consume_begin", "consumed", "retired")
STAGES = {
    "admission_wait_ms": ("queued", "granted"),
    "receive_ms": ("granted", "received"),
    "model_publish_wait_ms": ("received", "ready"),
    "consumer_wait_ms": ("ready", "consume_begin"),
    "consume_span_ms": ("consume_begin", "consumed"),
    "retire_wait_ms": ("consumed", "retired"),
    "slot_owned_ms": ("granted", "retired"),
}


def analyze(path):
    packets = {}
    issues = []
    with Path(path).open() as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("version") != 1 or row.get("clock") != "device_virtual_ns":
                raise ValueError("Unsupported slot trace version/clock")
            event = row["event"]
            if event not in EVENTS:
                raise ValueError(f"Unknown slot event: {event}")
            key = tuple(row[name] for name in ("controller", "session", "generation", "transfer_id"))
            packet = packets.setdefault(key, {name: row[name] for name in
                ("controller", "session", "generation", "transfer_id", "slots")})
            stamp = event + "_ns"
            if stamp in packet:
                raise ValueError(f"Duplicate {event}: {key}")
            packet[stamp] = row["ns"]
            packet["failed"] = packet.get("failed", False) or row["failed"]
            if event == "granted":
                if not 0 <= row["slot"] < row["slots"]:
                    raise ValueError(f"Invalid slot: {key}")
                packet["slot"] = row["slot"]
                packet["rescue"] = row["slot"] == row["slots"] - 1
            elif event not in ("queued",) and "slot" in packet and row["slot"] != packet["slot"]:
                raise ValueError(f"Slot changed inside packet: {key}")
            if event == "received":
                packet.update({name: row[name] for name in
                    ("packet_id", "bytes", "operation", "batch", "layer", "token_first", "token_count")})
    if not packets:
        raise ValueError("No asynchronous input slot records")
    occupancy = defaultdict(list)
    sessions = defaultdict(list)
    for key, packet in packets.items():
        times = [packet[event + "_ns"] for event in EVENTS if event + "_ns" in packet]
        if times != sorted(times):
            raise ValueError(f"Non-monotonic packet lifecycle: {key}")
        missing = [event for event in EVENTS if event + "_ns" not in packet]
        packet["complete"] = not missing and not packet["failed"]
        if missing or packet["failed"]:
            issues.append({"packet": list(key), "missing": missing, "failed": packet["failed"]})
        if not packet["complete"]:
            continue
        for name, (begin, end) in STAGES.items():
            packet[name] = (packet[end + "_ns"] - packet[begin + "_ns"]) / 1e6
        slot_key = key[:3] + (packet["slot"],)
        occupancy[slot_key].append(packet)
        sessions[key[:3]].append(packet)
    slot_rows = []
    for key, rows in sorted(occupancy.items()):
        rows.sort(key=lambda packet: packet["granted_ns"])
        for previous, following in zip(rows, rows[1:]):
            if following["granted_ns"] < previous["retired_ns"]:
                raise ValueError(f"Slot reused before retirement: {key}")
        slot_rows.append(dict(controller=key[0], session=key[1], generation=key[2], slot=key[3],
            rescue=rows[0]["rescue"], packets=len(rows),
            owned_sum_ms=sum(packet["slot_owned_ms"] for packet in rows)))
    session_rows = []
    for key, rows in sorted(sessions.items()):
        events = []
        waiting_events = []
        for packet in rows:
            events.extend(((packet["granted_ns"], 1), (packet["retired_ns"], -1)))
            waiting_events.extend(((packet["queued_ns"], 1), (packet["granted_ns"], -1)))
        occupied = peak = 0
        for _, change in sorted(events):
            occupied += change
            peak = max(peak, occupied)
        waiting = peak_waiting = 0
        for _, change in sorted(waiting_events):
            waiting += change
            peak_waiting = max(peak_waiting, waiting)
        session_rows.append(dict(controller=key[0], session=key[1], generation=key[2],
            configured_slots=rows[0]["slots"], peak_occupied_slots=peak,
            peak_waiting_packets=peak_waiting, packets=len(rows)))
    complete = [packet for packet in packets.values() if packet["complete"]]
    stages = {name: dict(sum_ms=sum(packet[name] for packet in complete),
                        mean_ms=sum(packet[name] for packet in complete) / len(complete),
                        max_ms=max(packet[name] for packet in complete))
              for name in STAGES} if complete else {}
    return dict(clock="device_virtual_ns", packets=len(packets), complete_packets=len(complete),
        issues=issues, slots=slot_rows, sessions=session_rows, stages=stages,
        packet_details=list(packets.values()),
        notes=["Async descriptor protocol only; timestamps are device virtual time, not Guest wall time.",
               "Stage sums overlap across packets; do not add them as end-to-end time.",
               "Receive includes fragment arrival/poller scheduling, not only DMA.",
               "Consume span includes pauses/backpressure; DRAIN also waits for NAND drain.",
               "Retired means slot ownership reusable, not Host has observed a CQE.",
               "Occupancy and stages use complete, successful packets only; inspect issues."])


def main():
    parser = argparse.ArgumentParser(description="Summarize asynchronous FDM input slot lifecycles")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = analyze(args.trace)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.csv:
        fields = ["controller", "session", "generation", "transfer_id", "packet_id", "slot", "rescue",
                  "batch", "layer", "token_first", "token_count", "bytes", "operation", "complete",
                  *(event + "_ns" for event in EVENTS), *STAGES]
        with args.csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(report["packet_details"])
    print(json.dumps({key: value for key, value in report.items() if key != "packet_details"}, indent=2))
    if args.require_complete and report["issues"]:
        raise SystemExit("Incomplete or failed slot lifecycles; inspect slot summary")


if __name__ == "__main__":
    main()
