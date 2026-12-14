import csv
import json
import statistics
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path


def report(folder, mode):
    groups = defaultdict(list)
    with (folder / "fdm-io-device.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if (row["source"] != "device" or not row["input"]
                    or row["operation"] != 1 or row["token_first"] != 0):
                continue
            begin, end = (row["virtual"][key] for key in ("dma_begin", "dma_end"))
            assert row["status"] == 0 and 0 < begin < end
            groups[row["bytes"] - 512].append(end - begin)
    count = sum(map(len, groups.values()))
    total_bytes = sum(size * len(times) for size, times in groups.items())
    total_ns = sum(map(sum, groups.values()))
    if total_bytes != 12800 * 2**20:
        raise ValueError(f"{mode}: expected 12.5 GiB of B32/P512 KV, got {total_bytes} bytes")
    print(f"{mode}: {count} fragments, DMA sum={total_ns/1e9:.4f} s, "
          f"KV={total_bytes / 2**30:.2f} GiB, {total_bytes / 2**30 * 1e9 / total_ns:.3f} GiB/s")
    for size, times in sorted(groups.items()):
        times.sort()
        print(f"  {size / 2**20:g} MiB x {len(times)}: "
              f"mean={statistics.mean(times)/1e3:.1f} us, "
              f"P50={statistics.median(times)/1e3:.1f} us, "
              f"P95={times[ceil(.95 * len(times)) - 1]/1e3:.1f} us")


if __name__ == "__main__":
    suite = Path(sys.argv[1])
    with (suite / "index.tsv").open() as source:
        for entry in csv.DictReader(source, delimiter="\t"):
            report(suite.parent / entry["raw_directory"], entry["mode"])
