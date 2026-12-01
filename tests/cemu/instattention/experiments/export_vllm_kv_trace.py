"""Export measured vLLM KV APPENDs and their received fragments, without KV contents."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def records(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def coordinates(row):
    return tuple(row[field] for field in ("session", "batch", "layer", "token_first"))


def export(run, output):
    result = json.loads((run / "result.json").read_text())
    stats = result["drain"][0]["statistics"]
    asynchronous = {"received": False, "consumed": True}[stats["completion_policy"]]
    packets_path = run / ("application-packets.jsonl" if asynchronous else "trace/packets.jsonl")
    packets = [row for row in records(packets_path) if row["phase"] in ("prefill", "decode")]
    if not packets or len(packets) != stats["client_append_commands"]:
        raise ValueError("Missing application APPENDs")
    if any(not row["success"] or row["end_ns"] < row["start_ns"] or
           row["completion_boundary"] != ("submission" if asynchronous else "write_return")
           for row in packets):
        raise ValueError("Failed APPEND or inconsistent application timing boundary")
    by_coord = {coordinates(row): row for row in packets}
    if (len(by_coord) != len(packets) or len({row["session"] for row in packets}) != 1 or
            len({row["packet_id"] for row in packets}) != len(packets)):
        raise ValueError("Expected one session and one APPEND per vLLM batch/layer/token position")
    session = packets[0]["session"]
    fragments = defaultdict(list)
    command_ids = set()
    for row in records(run / "fdm-slots.jsonl"):
        if row["session"] != session or row["event"] != "received" or row["operation"] != 1:
            continue
        coord = coordinates(row)
        key = (row["controller"], row["generation"], row["command_id"])
        if (coord not in by_coord or key in command_ids or row["failed"] or
                row["clock"] != "device_virtual_ns" or not 0 < row["payload_bytes"] <= row["bytes"] - 512):
            raise ValueError(f"Invalid or unmatched received fragment: {coord}, {key}")
        command_ids.add(key)
        fragments[coord].append(row)
    if len(command_ids) != stats["device_fragment_commands"] or any(
            sum(frag["payload_bytes"] for frag in fragments[coord]) != packet["payload_bytes"]
            for coord, packet in by_coord.items()):
        raise ValueError("Fragment count or per-APPEND KV byte total does not match")

    output.mkdir(parents=True, exist_ok=True)
    first_start = min(row["start_ns"] for row in packets)
    first_receive = min(row["ns"] for group in fragments.values() for row in group)
    with (output / "app-append.csv").open("w", newline="") as app_file, (
            output / "received-fragments.csv").open("w", newline="") as device_file:
        app = csv.writer(app_file)
        device = csv.writer(device_file)
        app.writerow(("app_packet_id", "phase", "batch", "layer", "token_first", "token_count",
                      "kv_bytes", "app_wire_bytes", "guest_start_rel_ns", "call_ns", "return_boundary",
                      "nvme_fragments", "decode_rows"))
        device.writerow(("app_packet_id", "phase", "controller", "generation", "command_id", "slot",
                         "kv_bytes", "wire_bytes", "device_received_rel_ns", "decode_rows_touched"))
        for packet in sorted(packets, key=lambda row: row["start_ns"]):
            group = fragments[coordinates(packet)]
            packet_id, phase = packet["packet_id"], packet["phase"]
            app.writerow((packet_id, phase, packet["batch"], packet["layer"], packet["token_first"],
                          group[0]["token_count"], packet["payload_bytes"], packet["bytes"],
                          packet["start_ns"] - first_start, packet["end_ns"] - packet["start_ns"],
                          packet["completion_boundary"], len(group), json.dumps(packet.get("decode_rows", []))))
            for frag in group:
                device.writerow((packet_id, phase, frag["controller"], frag["generation"],
                                 frag["command_id"], frag["slot"], frag["payload_bytes"], frag["bytes"],
                                 frag["ns"] - first_receive, json.dumps(frag.get("decode_rows", []))))
    manifest = dict(run=run.name, model=Path(result["model_directory"]).name,
                    session=session, io_mode="async" if asynchronous else "sync",
                    kv_pack_mode=stats["client_kv_pack_mode"], guest_origin_ns=first_start,
                    device_origin_ns=first_receive, phases={})
    for phase in ("prefill", "decode"):
        rows = [row for row in packets if row["phase"] == phase]
        count = sum(len(fragments[coordinates(row)]) for row in rows)
        size = sum(row["payload_bytes"] for row in rows)
        manifest["phases"][phase] = dict(appends=len(rows), kv_bytes=size, received_fragments=count)
        print(f"{phase}: {len(rows)} APPEND, {size / 2**20:g} MiB KV, {count} NVMe fragments")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
