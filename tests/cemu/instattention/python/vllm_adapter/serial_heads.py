"""Synchronous head sharding; each child owns an ordinary single-CSD binding."""

from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import re

import numpy as np

from .session import Session


def verify_endpoint(config):
    match = re.fullmatch(r"/dev/nvme(\d+)c3", config.control_path)
    if not match or config.namespace_path != f"/dev/ng{match[1]}n3":
        raise ValueError("control and compute namespace must belong to the same CSD")
    mount = Path(config.fdm_directory).parent
    if not mount.is_mount() or mount.stat().st_dev != os.stat(f"/dev/nvme{match[1]}m2").st_rdev:
        raise ValueError(f"{mount} must be the FDM mount of {config.control_path}")


class HeadStores:
    def __init__(self, stores, group_wait=False):
        self.stores = stores
        self.group_wait = group_wait
        self.client_queue_depth = 1
        self.decode_row_capacity = min(store.decode_row_capacity for store in stores)

    def append_batch(self, stream, token, keys, values, *, prepared=None, decode_rows=()):
        from _cemu_client import write_kv_shards_serial

        heads = self.stores[0].heads
        count = len(self.stores)
        base, head = divmod(stream, count * heads)
        if head:
            raise ValueError("serial head routing requires a full logical head range")
        if prepared is None:
            def split(array):
                tokens, columns, dim = array.shape
                rows = len(decode_rows) or 1
                grouped = array.reshape(tokens, rows, count, heads, dim)
                return tuple(grouped[:, :, index].reshape(tokens, rows * heads, dim) for index in range(count))
            keys, values = split(keys), split(values)
            prepared = (None,) * count
        with ExitStack() as stack:
            commands = []
            for store, key, value, packet in zip(self.stores, keys, values, prepared, strict=True):
                writer, (header, packed) = stack.enter_context(store.prepare_append(
                    base * heads, token, key, value, prepared=packet, decode_rows=decode_rows))
                commands.append((writer.__self__, header, packed))
            with ExitStack() as completions:
                if self.group_wait:
                    for client, _, _ in commands:
                        completions.callback(client.drain_writes)
                write_kv_shards_serial(commands)


class HeadDevices:
    def __init__(self, devices, group_wait=False):
        self.devices = devices
        self.group_wait = group_wait
        self.decode_count = 0

    def run_decode(self, query, layer, tokens, means, *, batch_rows, output=None):
        if output is None:
            output = np.empty_like(query)
        count = len(self.devices)
        slices = np.split(output, count, axis=1)
        inputs = zip(self.devices, np.split(query, count, axis=1), np.split(means, count, axis=1), strict=True)
        if self.group_wait:
            with ExitStack() as leases:
                pairs = [(device, leases.enter_context(device.prepared_group_decode(
                    part, layer, tokens, mean, batch_rows=batch_rows))) for device, part, mean in inputs]
                self.devices[0].execute_prepared_group(pairs)
                for (device, request), target in zip(pairs, slices, strict=True):
                    target[:] = device.collect_decode(request)
        else:
            for (device, part, mean), target in zip(inputs, slices, strict=True):
                target[:] = device.run_decode(part, layer, tokens, mean, batch_rows=batch_rows)
        self.decode_count += 1
        return output


class SerialHeadSession(Session):
    def __init__(self, config, *geometry, **kwargs):
        super().__init__(config, *geometry, **kwargs)
        mode = os.getenv("CEMU_DUAL_TRANSPORT", "serial")
        self.group_wait = mode == "group"
        expected = ("async", "uring") if self.group_wait else ("sync", "ioctl")
        if (mode not in ("serial", "group") or self.kv_heads % config.csd_count or self.pack_mode == "legacy" or
                (os.getenv("CEMU_FDM_IO_MODE", "sync"), os.getenv("CEMU_IO_BACKEND", "ioctl")) != expected):
            raise ValueError("sharding requires divisible KV heads, direct packing, and serial sync/ioctl or group async/uring")
        self.children = []

    def open(self):
        self.check_ready()
        if self.store is not None:
            return self
        configs = [replace(self.config, second_csd=None, additional_csds=(), **endpoint)
                   for endpoint in ({}, *self.config.peers)]
        for config in configs:
            verify_endpoint(config)
        try:
            for config in configs:
                child = Session(config, self.layers, self.query_heads // len(configs), self.kv_heads // len(configs),
                                self.head_dim, self.scale, profiler=self.profiler)
                self.children.append(child)
                child.open()
            self.store = HeadStores([child.store for child in self.children], self.group_wait)
            self.device = HeadDevices([child.device for child in self.children], self.group_wait)
        except BaseException as error:
            self.failure = error
            self.close()
            raise
        return self

    def close(self):
        if self.closed:
            return
        self.closed = True
        with ExitStack() as cleanup:
            for child in reversed(self.children):
                child.failure = self.failure or child.failure
                cleanup.callback(child.close)
        if self.failure is None and self.children:
            self.final_statistics = dict(shards=[
                dict(child.final_statistics, attention_exec_count=child.device.decode_count)
                for child in self.children])
