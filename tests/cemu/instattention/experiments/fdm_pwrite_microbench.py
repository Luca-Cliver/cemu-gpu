"""Idle, single-command ordinary FDM pwrite control for a 4 KiB Decode KV."""

import argparse
import json
import mmap
import os
from pathlib import Path

from pwrite_stack_trace import parse_guest, summarize


DATA_BYTES = 4096
PREFIX_BYTES = 512
WIRE_BYTES = DATA_BYTES + PREFIX_BYTES


def write_loop(path, count):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.posix_fallocate(descriptor, 0, 2 * DATA_BYTES)
        with mmap.mmap(-1, 2 * DATA_BYTES) as buffer:
            # 与 direct KV 源缓冲一致：写起点在页尾，前 512 B 只是普通数据。
            with memoryview(buffer)[DATA_BYTES - PREFIX_BYTES:] as source:
                source[:] = os.urandom(WIRE_BYTES)
                for index in range(count):
                    source[0] = index % 256
                    if os.pwrite(descriptor, source, 0) != WIRE_BYTES:
                        raise OSError("short FDM pwrite")
                expected = bytes(source)
                source[:] = bytes(WIRE_BYTES)
                if os.preadv(descriptor, [source], 0) != WIRE_BYTES or source != expected:
                    raise ValueError("final FDM readback mismatch")
    finally:
        os.close(descriptor)
        path.unlink()


def breakdown(calls):
    samples = {name: [] for name in ("pwrite", "enter_to_sq", "sq_to_cq", "cq_to_exit", "outside_roundtrip")}
    for call in calls:
        if (call["bytes"], call["returned"], call["offset"], len(call["commands"])) != (
                WIRE_BYTES, WIRE_BYTES, 0, 1):
            raise ValueError(f"not a successful single-command {WIRE_BYTES} B pwrite: {call}")
        command = call["commands"][0]
        if (command["nsid"], command["opcode"], command["bytes"], command["status"]) != (
                2, 5, WIRE_BYTES, 0):
            raise ValueError(f"not a successful FDM memory write: {command}")
        enter, sq, cq, end = call["enter"], command["sq_copy"], command["cq_seen"], call["exit"]
        if not enter <= sq <= cq <= end or end == enter:
            raise ValueError(f"invalid Guest timestamps: {call}")
        samples["pwrite"].append(end - enter)
        samples["enter_to_sq"].append(sq - enter)
        samples["sq_to_cq"].append(cq - sq)
        samples["cq_to_exit"].append(end - cq)
        samples["outside_roundtrip"].append((sq - enter) + (end - cq))
    if not calls:
        raise ValueError("no measured pwrite calls")
    total = sum(samples["pwrite"])
    return {name: dict(summarize(values), percent_of_pwrite=100 * sum(values) / total)
            for name, values in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "report"))
    parser.add_argument("path", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=4096)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations positive")
    count = args.warmup + args.iterations
    if args.action == "write":
        write_loop(args.path, count)
        return
    trace = args.run / "trace"
    metadata = json.loads((trace / "capture.json").read_text())
    if (metadata["command_exit"] or metadata["lost_events"] or metadata["reader_errors"]
            or metadata["trace_clock"] != "mono"
            or not metadata["clocksource_before"] == metadata["clocksource_after"] == "hpet"):
        raise ValueError("invalid or incomplete capture; inspect capture.json")
    with (trace / "guest.trace").open() as stream:
        calls = parse_guest(stream, filename=args.path.name)
    if len(calls) != count:
        raise ValueError(f"expected {count} pwrites including warmup, found {len(calls)}")
    stages = breakdown(calls[args.warmup:])
    result = dict(bytes_per_write=WIRE_BYTES, offset=0, depth=1, warmup=args.warmup,
                  iterations=args.iterations, guest_stages=stages)
    (args.run / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.iterations} ordinary FDM writes; {WIRE_BYTES} B, one NVMe command per measured write")
    print(f"{'Guest interval':20} {'mean(us)':>10} {'p95(us)':>10} {'% pwrite':>10}")
    for name, stats in stages.items():
        print(f"{name:20} {stats['average_us']:10.2f} {stats['p95_us']:10.2f} {stats['percent_of_pwrite']:10.2f}")


if __name__ == "__main__":
    main()
