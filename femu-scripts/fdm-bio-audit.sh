#!/bin/bash
set -euo pipefail
export LC_ALL=C
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
spec="$repo/build/fdm-bio-audit.probes"

case "${1:-}" in
prepare)
    kernel=${2:-"$repo/../linux-cemu"}
    perf=${PERF:-perf}
    image="$kernel/vmlinux"
    source_file="$kernel/block/blk-merge.c"
    # 取 split 标签后写出 nsegs 的那一行，而非正常不拆分的返回分支。
    line=$(awk '/^struct bio \*bio_split_rw\(/ {active=1} active && /^split:/ {cut=1}
        cut && /\*segs = nsegs;/ {print NR; exit}' "$source_file")
    test -n "$line"
    id=$(readelf -n "$image" | awk '/Build ID:/ {print $NF}')
    [[ "$id" =~ ^[0-9a-f]+$ ]]
    temp=$(mktemp "$spec.XXXXXX")
    trap 'rm -f -- "$temp"' EXIT
    printf '%s\n' "$id" > "$temp"
    "$perf" probe -k "$image" -D 'kv_input=fdmfs_submit_fragment bytes=bio->bi_iter.bi_size:u32 vecs=bio->bi_vcnt:u16' >> "$temp"
    "$perf" probe -k "$image" -D "kv_cut=blk-merge.c:$line nseg=nsegs:u32 cut=bytes:u32 orig=bio->bi_iter.bi_size:u32 frag=bio->bi_cemu.fragment:x64" >> "$temp"
    [[ $(wc -l < "$temp") == 3 ]]
    grep -q '^p:probe/kv_input fdmfs_submit_fragment+' "$temp"
    grep -q '^p:probe/kv_cut bio_split_rw+' "$temp"
    chmod 644 "$temp"
    mv "$temp" "$spec"
    cat "$spec"
    ;;
run)
    shift
    (( $# > 0 )) || { echo 'Pass the benchmark command after run.' >&2; exit 1; }
    [[ $EUID == 0 && -b /dev/nvme0m2 ]] || { echo 'Run as root inside the CEMU Guest.' >&2; exit 1; }
    mapfile -t probes < "$spec"
    python3 - "${probes[0]}" <<'PY'
import struct, sys
from pathlib import Path
notes = Path("/sys/kernel/notes").read_bytes()
pos = 0
while pos + 12 <= len(notes):
    namesz, descsz, kind = struct.unpack_from("=III", notes, pos)
    pos += 12
    name = notes[pos:pos + namesz]
    pos += (namesz + 3) & ~3
    desc = notes[pos:pos + descsz]
    pos += (descsz + 3) & ~3
    if kind == 3 and name == b"GNU\0" and desc.hex() == sys.argv[1]:
        break
else:
    sys.exit("Guest kernel build ID differs from the probe definitions; not tracing.")
PY
    trace=/sys/kernel/tracing
    mountpoint -q "$trace" || mount -t tracefs tracefs "$trace"
    output=$(mktemp -d /root/fdm-bio-audit.XXXXXX)
    group=fdm_audit_${output##*.}
    instance="$trace/instances/$group"
    mkdir "$instance"
    cleanup() {
        rmdir "$instance"
        for event in kv_cut kv_input; do
            if [[ -d "$trace/events/$group/$event" ]]; then
                printf '%s\n' "-:$group/$event" >> "$trace/kprobe_events"
            fi
        done
    }
    trap cleanup EXIT
    for probe in "${probes[@]:1}"; do
        printf '%s\n' "${probe/p:probe\//p:$group/}" >> "$trace/kprobe_events"
    done
    events="$instance/events/$group"
    # 不逐条打印：仅聚合比单 token 写更大的 FDM bio 和已标记的真实 split。
    echo 'hist:keys=bytes,vecs:sort=hitcount.descending if bytes > 4096' > "$events/kv_input/trigger"
    echo 'hist:keys=orig,cut,nseg:sort=hitcount.descending if frag != 0' > "$events/kv_cut/trigger"
    echo 1 > "$instance/tracing_on"
    echo "Bio audit directory: $output"
    status=0
    "$@" || status=$?
    echo 0 > "$instance/tracing_on"
    for event in kv_input kv_cut; do
        cat "$events/$event/hist" > "$output/$event.txt"
        head -12 "$output/$event.txt"
        tail -4 "$output/$event.txt"
    done
    if mountpoint -q /root/cemu-logs; then cp -r -- "$output" /root/cemu-logs/; fi
    exit "$status"
    ;;
*) echo "Usage: $0 prepare [kernel-tree] | run command [args...]" >&2; exit 2 ;;
esac
