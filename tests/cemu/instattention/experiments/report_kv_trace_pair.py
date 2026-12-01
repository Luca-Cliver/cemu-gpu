"""Summarize a completed same-calibration vLLM sync/async pair for FPGA IO replay."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def device_commands(path, output, expected_fragments, expected_execs):
    commands = []
    counts = Counter()
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            if row["source"] != "device":
                continue
            stamps = row["virtual"]
            if row["status"] or not 0 < stamps["sq_seen"] <= stamps["cq_end"]:
                raise ValueError(f"failed or incomplete device command in {path}")
            if stamps["exec_enter"]:
                kind = "exec"
            elif row["input"]:
                kind = {1: "kv_append", 2: "kv_drain"}[row["operation"]]
            else:
                kind = {2: "fdm_read", 5: "fdm_write"}[row["opcode"]]
            counts[kind] += 1
            commands.append((stamps["sq_seen"], stamps["cq_end"], kind, row["controller"],
                             row["nsid"], row["qid"], row["cid"], row["opcode"],
                             row["offset"] if kind != "exec" else "",
                             row["bytes"] if kind != "exec" else ""))
    if (counts["kv_append"], counts["kv_drain"], counts["exec"]) != (expected_fragments, 1, expected_execs):
        raise ValueError(f"device command counts disagree with run statistics: {counts}")
    commands.sort(key=lambda command: command[0])
    origin = commands[0][0]
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sq_rel_ns", "cq_rel_ns", "kind", "controller", "nsid", "qid", "cid",
                         "opcode", "device_offset", "wire_bytes"))
        for start, end, *fields in commands:
            writer.writerow((start - origin, end - origin, *fields))


def report(suite, length):
    with (suite / "index.tsv").open() as stream:
        rows = [row for row in csv.DictReader(stream, delimiter="\t") if int(row["prompt_tokens"]) == length]
    if sorted(row["mode"] for row in rows) != ["async", "sync"]:
        raise ValueError("a completed sync and async pair is required")
    previous = None
    summary = []
    details = []
    for row in sorted(rows, key=lambda row: row["mode"] != "sync"):
        mode = row["mode"]
        run, compact = suite.parent / row["raw_directory"], suite / row["compact_directory"]
        result = read_json(run / "result.json")
        manifest = read_json(compact / "manifest.json")
        signature = (manifest["model"], manifest["kv_pack_mode"], (run / "softmax.json").read_bytes(),
                     [(item["prompt_token_ids"], item["token_ids"]) for item in result["outputs"]])
        if manifest["io_mode"] != mode or (previous is not None and signature != previous):
            raise ValueError("mode, model, packing, calibration, or token comparison failed")
        previous = signature
        timing = result["timing"]
        metrics = timing["metrics"]
        session = metrics["session.open_wall"]["total_ns"] / 1e9
        prefill = timing["phases"]["prefill"]["seconds"]
        decode = timing["phases"]["decode"]["seconds"]
        generate = result["generate_seconds"]
        summary.append((mode, result["initialize_seconds"], session, prefill, prefill - session,
                        decode, generate, generate - session, result["drain_rpc_seconds"],
                        result["generate_and_drain_seconds"]))
        for clock, scopes in (("guest_wall", metrics), ("cuda_stream", timing["cuda_diagnostics"])):
            for name, metric in sorted(scopes.items()):
                details.append((mode, clock, name, metric["count"], metric["total_ns"] / 1e9))
        drain = result["drain"][0]
        device_commands(run / "fdm-io-device.jsonl", compact / "device-commands.csv",
                        drain["statistics"]["device_fragment_commands"], drain["attention_exec_count"])
    for name, fields, data in (
            ("stage-summary", ("mode", "initialize_s", "session_open_s", "prefill_raw_s",
                               "prefill_net_s", "decode_s", "generate_raw_s", "generate_net_s",
                               "drain_s", "generate_plus_drain_s"), summary),
            ("stage-detail", ("mode", "clock", "scope", "calls", "cumulative_s"), details)):
        with (suite / f"p{length}-{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(data)
    print("mode   Prefill净(s)  Decode(s)  生成净(s)  drain(s)  原始生成+drain(s)")
    for mode, _, _, _, prefill, decode, _, generate, drain, total in summary:
        print(f"{mode:5} {prefill:11.4f} {decode:10.4f} {generate:10.4f} {drain:9.4f} {total:18.4f}")
    print("净时间仅扣 session.open；detail 中的计时嵌套或重叠，不相加。")
    print("device-commands.csv 按设备 SQ 时间排序；不含数据内容，EXEC 不作为数据搬移。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--length", type=int, default=1024)
    args = parser.parse_args()
    report(args.suite, args.length)
