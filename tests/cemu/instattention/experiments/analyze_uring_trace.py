import argparse
from collections import defaultdict
import json
from pathlib import Path


def union_ns(intervals):
    total = 0
    previous = None
    for start, end in sorted(intervals):
        if previous is None or start > previous:
            total += end - start
        elif end > previous:
            total += end - previous
        previous = max(previous or end, end)
    return total


def load(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(records) < 2 or records[0].get("type") != "header" or records[-1].get("type") not in ("end", "checkpoint"):
        raise ValueError(f"incomplete trace: {path}")
    header, footer = records[0], records[-1]
    if header.get("version") != 1 or header.get("clock") != "CLOCK_MONOTONIC":
        raise ValueError("unsupported clock or trace version")
    rows = []
    for row in records[1:-1]:
        if row.get("type") == "checkpoint":
            if row.get("records") != len(rows) or row.get("write_errors"):
                raise ValueError("invalid trace checkpoint")
        else:
            rows.append(row)
    if footer.get("write_errors") or footer.get("records") != len(rows) or footer.get("issued", len(rows)) != len(rows):
        raise ValueError("trace lost records or encountered write errors")
    identities = set()
    for row in rows:
        if row.get("type") != "request" or row["id"] in identities:
            raise ValueError("duplicate or invalid request record")
        identities.add(row["id"])
        row["pid"] = header["pid"]
        row["submission_mode"] = header.get("submission_mode", "dispatcher")
        if row["exception"]:
            continue
        stamps = [row[field + "_ns"] for field in (
            "created", "ready", "queued", "sqe", "submit_begin", "submit_end", "cqe", "released")]
        if stamps[0] <= 0 or stamps != sorted(stamps):
            raise ValueError("non-monotonic or incomplete request timestamps")
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["operation"]].append(row)
    stages = {
        "source_prepare": ("created", "ready"),
        "transport_admission": ("ready", "queued"),
        "admitted_to_sqe": ("queued", "sqe"),
        "sq_prepare_to_submit": ("sqe", "submit_begin"),
        "submit_call": ("submit_begin", "submit_end"),
        "submit_to_cqe_observed": ("submit_begin", "cqe"),
        "completion_to_release": ("cqe", "released"),
        "request_lifetime": ("created", "released"),
    }
    output = {}
    for operation, entries in groups.items():
        complete = [row for row in entries if not row["exception"]]
        failed = [row for row in entries if row["exception"] or row["status"] < 0 or
                  operation in ("read", "write", "copy") and row["status"] != row["bytes"] or
                  operation == "execute" and row["status"] != 0]
        histogram = defaultdict(int)
        for row in entries:
            histogram[row["bytes"]] += 1
        timing = {}
        for stage, (start, end) in stages.items():
            intervals = [(row[start + "_ns"], row[end + "_ns"]) for row in complete]
            timing[stage] = dict(sum_s=sum(end - start for start, end in intervals) / 1e9,
                                 union_s=union_ns(intervals) / 1e9)
        output[operation] = dict(requests=len(entries), failed=len(failed),
            requested_MiB=sum(row["bytes"] for row in entries) / 1024**2,
            size_distribution=[dict(bytes=size, KiB=size / 1024, requests=count)
                               for size, count in sorted(histogram.items())], stages=timing)
    return output


def analyze(paths, phases=None):
    rows = [row for path in paths for row in load(path)]
    if len({(row["pid"], row["id"]) for row in rows}) != len(rows):
        raise ValueError("duplicate process/request identity: mixed or repeated files")
    events = []
    for row in rows:
        if row["exception"]:
            continue
        owned_bytes = row["bytes"] if row["owned_source"] else 0
        events += [(row["queued_ns"], 1, owned_bytes), (row["released_ns"], -1, -owned_bytes)]
    active = peak = memory = peak_memory = 0
    for _, delta, size in sorted(events):
        active += delta
        memory += size
        peak = max(peak, active)
        peak_memory = max(peak_memory, memory)
    report = dict(version=1, clock="CLOCK_MONOTONIC", requests=len(rows),
        submission_modes=sorted({row["submission_mode"] for row in rows}),
        operations=summarize(rows), peak_observed_inflight=peak,
        peak_queued_owned_source_MiB=peak_memory / 1024**2, requests_detail=rows,
        software_stack_share=None, notes=[
            "CQE time is userspace observation, not hardware completion publication.",
            "EXEC bytes describe command metadata, not NAND traffic; file bytes include protocol padding.",
            "Source preparation excludes earlier GPU export, Python packing and per-KV-queue credit waiting.",
            "Stage sums overlap across requests; submit_call and submit_to_cqe_observed also overlap.",
            "queued_ns is transport admission (legacy dispatcher enqueue, or caller-direct credit acquisition); admitted_to_sqe is not a dispatcher wait in caller-direct mode.",
            "The legacy peak_queued_owned_source_MiB field measures admitted owned sources; it excludes allocation before admission and release after a trace exception.",
            "No subtraction of Host device-clock intervals from Guest monotonic time: software-stack share is not inferred.",
            "Tracing is opt-in and adds timestamp/formatting/buffered-output overhead; compare with an untraced run.",
        ])
    payloads = defaultdict(list)
    for row in rows:
        payloads[row.get("payload_kind", "unclassified")].append(row)
    report["payloads"] = {kind: dict(requests=len(entries),
        requested_MiB=sum(row["bytes"] for row in entries) / 1024**2) for kind, entries in payloads.items()}
    if phases:
        profile = json.loads(Path(phases).read_text())
        if profile.get("clock") != "clock_gettime(CLOCK_MONOTONIC)" or profile.get("dropped", 0):
            raise ValueError("incompatible or incomplete phase trace")
        report["phase_io_coverage"] = []
        intervals = [(row["created_ns"], row["released_ns"]) for row in rows if not row["exception"]]
        for phase in profile["intervals"]:
            if phase["name"] not in ("framework.prefill_iteration_wall", "framework.decode_iterations_wall",
                                     "pipeline.generate_wall"):
                continue
            start, end = phase["start_ns"], phase["end_ns"]
            clipped = [(max(start, lower), min(end, upper)) for lower, upper in intervals
                       if lower < end and upper > start]
            covered = union_ns(clipped)
            report["phase_io_coverage"].append(dict(name=phase["name"], wall_s=(end - start) / 1e9,
                io_lifetime_union_s=covered / 1e9, outside_tracked_io_s=(end - start - covered) / 1e9))
        report["notes"].append("Phase IO coverage includes device work and waiting, NOT software-only or critical-path time.")
    return report


def main():
    parser = argparse.ArgumentParser(description="Summarize Guest io_uring submission/completion lifetimes")
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--phases", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.traces, args.phases)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for operation, row in report["operations"].items():
        print(f"[uring] {operation}: requests={row['requests']}, requested={row['requested_MiB']:.3f} MiB, "
              f"failed={row['failed']}, lifetime_union={row['stages']['request_lifetime']['union_s']:.6f}s")
    print("[uring] These intervals include device time; no software-only percentage is inferred.")


if __name__ == "__main__":
    main()
