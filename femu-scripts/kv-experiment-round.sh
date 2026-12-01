# Sourced by the two Guest full-model runners.
case "${CEMU_KV_REUSE_VM:-0}" in
    0|1) ;;
    *) echo 'CEMU_KV_REUSE_VM must be 0 or 1' >&2; exit 1 ;;
esac
exec 9>/run/cemu-kv-experiment.lock
flock -n 9 || { echo 'Another KV experiment is running.' >&2; exit 1; }

declare -A kv_trace_start
kv_round_begin() {
    local name path
    for name in device-timeline.jsonl fdm-io-device.jsonl fdm-slots.jsonl fdm-ingress.csv; do
        path="/root/cemu-logs/$name"
        kv_trace_start[$name]=0
        if [[ -e $path ]]; then
            kv_trace_start[$name]=$(stat -c %s -- "$path")
        fi
    done
}

kv_copy_trace() {
    local name=$1 start=${kv_trace_start[$1]} path="/root/cemu-logs/$1"
    [[ $(stat -c %s -- "$path") -ge $start ]] || { echo "Trace truncated: $path" >&2; return 1; }
    tail -c "+$((start + 1))" -- "$path" > "$run/$name"
}

kv_round_finish() {
    if [[ -n $(sed -n 's/^fdm_ingress_trace=//p' "$settings") ]]; then
        kv_copy_trace fdm-ingress.csv
    fi
    if [[ ${CEMU_KV_REUSE_VM:-0} == 1 ]]; then
        test "$(findmnt -n -o FSTYPE /mnt/fdm0)" = fdmfs
        test "$(findmnt -n -o SOURCE /mnt/fdm0)" = /dev/nvme0m2
        local remaining
        remaining=$(find /mnt/fdm0 -mindepth 1 -maxdepth 1 -print -quit)
        [[ -z $remaining ]] || { echo "FDM file still present: $remaining; refusing release" >&2; return 1; }
        CEMU_IO_BACKEND=ioctl "$1" -m native_kv_client --device /dev/ng0n1 \
            --release-experiment "$run/result.json"
    fi
}
