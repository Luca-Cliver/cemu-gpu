"""Synchronous write-only FDMFS target. Each successful return is a block I/O completion."""

import fcntl
import os
import secrets
import struct
import time

from _cemu_client import check_ssd_input
from cemu_flexgen.fdm_kvbuffer_store import APPEND_HEADER


class SsdPrefillStore:
    client_queue_depth = 1
    decode_row_capacity = 0

    def __init__(self, path, layers, heads, dim, max_tokens):
        self.layers, self.heads = layers, heads
        self.session = secrets.randbits(63) + 1
        self.count = self.payload_bytes = self.write_ns = self.last_return_ns = 0
        self.sealed = False
        self.fd = os.open(path, os.O_WRONLY | os.O_DIRECT | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            check_ssd_input(self.fd)
            max_wire = ((512 + max_tokens * heads * dim * 4 + 511) // 512) * 512
            config = struct.pack("=QQ6I", self.session, 1, max_wire, 4198400, dim, 2, 2, 0)
            # Linux x86-64 的 _IOW('F', 0xe1, struct fdm_ssd_input_config)。
            fcntl.ioctl(self.fd, 0x400046e1 | (len(config) << 16), config)
        except BaseException:
            self.close()
            raise

    def append_batch(self, stream, start, keys, values, *, prepared):
        if self.sealed or start or prepared is None:
            raise ValueError("SSD sink only accepts packed, full Prefill")
        batch, layer = divmod(stream // self.heads, self.layers)
        size = len(prepared)
        wire = ((512 + size + 511) // 512) * 512
        header = APPEND_HEADER.pack(0x31564B46, 2, 512, 1, self.session, 1, self.count + 1,
                                    wire, size, batch, layer, 0, self.heads, 0, len(keys), 1)
        view = prepared.ssd_wire_view(header.ljust(512, b"\0"))
        before = time.monotonic_ns()
        written = os.pwrite(self.fd, view, 0)
        self.last_return_ns = time.monotonic_ns()
        if written != wire:
            raise OSError(f"short SSD APPEND: {written}/{wire}")
        self.write_ns += self.last_return_ns - before
        self.payload_bytes += size
        self.count += 1

    def drain(self):
        # 同步 pwrite 已全部返回；不发计算、额外写或 flush。
        self.sealed = True

    def statistics(self):
        return dict(sealed=self.sealed, failed=False, append_packets=self.count,
                    kv_payload_bytes=self.payload_bytes, pwrite_ns=self.write_ns,
                    last_pwrite_return_monotonic_ns=self.last_return_ns)

    def close(self):
        os.close(self.fd)
