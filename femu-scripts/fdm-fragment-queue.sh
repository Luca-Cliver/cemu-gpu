# Sourced only by the opt-in large-fragment Guest benchmark.
fdm_restore_fragment_queue() {
    [[ $(<"$fdm_queue_limit") != "$fdm_saved_queue_kib" ]] || return 0
    if ! printf '%s\n' "$fdm_saved_queue_kib" > "$fdm_queue_limit" ||
       [[ $(<"$fdm_queue_limit") != "$fdm_saved_queue_kib" ]]; then
        echo "Failed to restore $fdm_queue_limit to $fdm_saved_queue_kib KiB" >&2
        return 1
    fi
    echo "Restored $fdm_queue_limit to $fdm_saved_queue_kib KiB"
}

fdm_raise_fragment_queue() {
    local controller=$1 wire_bytes=$2 settings=$3
    local namespace queue target hardware before effective
    local -a matches=()
    # FDM facade 转发给 nvme_find_get_ns(ctrl, 1) 对应的路径盘，不是 multipath head。
    for namespace in "$controller"/nvme*n*; do
        if [[ -f "$namespace/nsid" && $(<"$namespace/nsid") == 1 && -d "$namespace/queue" ]]; then
            matches+=("$namespace")
        fi
    done
    if (( ${#matches[@]} != 1 )); then
        echo "Expected one backing NSID 1 queue under $controller; found ${#matches[@]}" >&2
        return 1
    fi
    queue=${matches[0]}/queue
    before=$(<"$queue/max_sectors_kb")
    hardware=$(<"$queue/max_hw_sectors_kb")
    target=$(((wire_bytes + 1023) / 1024))
    if (( target > hardware )); then
        echo "Slot needs $target KiB; $queue hardware limit is $hardware KiB. Choose a smaller CEMU_FDM_FRAGMENT_BYTES." >&2
        return 1
    fi
    if (( target > before )); then
        fdm_queue_limit=$queue/max_sectors_kb
        fdm_saved_queue_kib=$before
        trap 'fdm_restore_fragment_queue || exit 1' EXIT
        printf '%s\n' "$target" > "$fdm_queue_limit" || return 1
    fi
    effective=$(<"$queue/max_sectors_kb")
    if (( effective < target )); then
        echo "Effective queue limit $effective KiB is below requested $target KiB" >&2
        return 1
    fi
    printf 'fdm_queue_path=%s\nfdm_queue_before_kib=%s\nfdm_queue_effective_kib=%s\nfdm_queue_hw_kib=%s\nfdm_queue_max_segments=%s\n' \
        "$queue" "$before" "$effective" "$hardware" "$(<"$queue/max_segments")" | tee -a "$settings"
}
