import ctypes
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
DESCRIPTOR = struct.Struct("<4I6Q6IQ")
CONFIG = struct.Struct("<6IQ")
SESSION = 0x123456789abcdef0
GENERATION = 0x3456789012345678
TRANSFER = 0x567890123456789a
FIELDS = (
    "magic", "version", "bytes", "operation", "session_id", "generation",
    "transfer_id", "request_id", "wire_bytes", "token_first", "batch", "layer",
    "head_first", "head_count", "token_count", "batch_count", "reserved",
)


def descriptor(**changes):
    values = dict(zip(FIELDS, (
        0x31414b46, 1, 96, 1, SESSION, GENERATION, TRANSFER, 9,
        512 + 2 * 2 * 4 * 3 * 128 * 2, 100, 2, 3, 4, 4, 3, 2, 0,
    )))
    values.update(changes)
    return DESCRIPTOR.pack(*(values[field] for field in FIELDS))


class FdmProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="fdm-protocol-")
        cls.addClassCleanup(cls.directory.cleanup)
        directory = Path(cls.directory.name)
        source = directory / "protocol.c"
        source.write_text(r'''
#include "fdm_kv_protocol.h"
#include <string.h>

int decode(const void *wire, size_t bytes, uint64_t transfer, uint64_t packet,
           void *output)
{
    FDMKV_Identity_t identity = {0};
    FDMKV_Geometry_t geometry = {0};
    identity.session_id = 0x123456789abcdef0ULL;
    identity.generation = 0x3456789012345678ULL;
    geometry.batches = 8;
    geometry.layers = 40;
    geometry.heads = 40;
    geometry.head_dim = 128;
    geometry.element_bytes = 2;
    geometry.max_tokens = 1ULL << 34;
    return fdm_kv_admission_decode(wire, bytes, &identity, &geometry,
                                  transfer, packet, output);
}

int config(const void *wire, size_t bytes, uint32_t slots, uint64_t tokens,
           void *output)
{
    return fdm_kv_io_config_decode(wire, bytes, slots, tokens, output);
}

int matches(const void *wire, size_t field_offset, uint32_t value)
{
    FDMKV_AdmissionDescriptor_t parsed;
    FDMKV_AppendHeader_t header = {0};
    if (!decode(wire, 96, 0x567890123456789aULL, fdm_kv_wire_u64(wire, 48), &parsed))
        return 0;
    header.magic = CEMU_FDM_KV_PACKET_MAGIC;
    header.version = CEMU_FDM_KV_LAYER_PACKET_VERSION;
    header.header_bytes = CEMU_FDM_KV_PACKET_HEADER_BYTES;
    header.operation = parsed.operation;
    header.session_id = parsed.session_id;
    header.generation = parsed.generation;
    header.request_id = parsed.request_id;
    header.wire_bytes = parsed.wire_bytes;
    header.token_first = parsed.token_first;
    header.batch = parsed.batch;
    header.layer = parsed.layer;
    header.head_first = parsed.head_first;
    header.head_count = parsed.head_count;
    header.token_count = parsed.token_count;
    header.batch_count = parsed.batch_count;
    if (field_offset < sizeof(header) && sizeof(value) <= sizeof(header) - field_offset)
        memcpy((uint8_t *)&header + field_offset, &value, sizeof(value));
    return fdm_kv_admission_matches_header(&parsed, &header);
}
''')
        library = directory / "protocol.so"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared",
                        "-fPIC", "-I", str(ROOT / "hw/femu"), str(source), "-o", str(library)], check=True)
        cls.library = ctypes.CDLL(str(library))
        cls.library.decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64,
                                       ctypes.c_uint64, ctypes.c_void_p]
        cls.library.config.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
                                       ctypes.c_uint64, ctypes.c_void_p]
        cls.library.matches.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]

    def decode(self, payload, *, transfer=TRANSFER, packet=None, size=None):
        if packet is None:
            packet = struct.unpack_from("<Q", payload, 48)[0]
        output = ctypes.create_string_buffer(b"\xa5" * 96, 96)
        result = self.library.decode(payload, len(payload) if size is None else size,
                                     transfer, packet, output)
        if not result:
            self.assertEqual(output.raw, b"\xa5" * 96)
        return result

    def test_valid_multibatch_descriptor_and_large_token(self):
        self.assertEqual(self.decode(descriptor()), 1)
        self.assertEqual(self.decode(descriptor(token_first=(1 << 33) + 5)), 1)
        self.assertEqual(self.decode(descriptor(token_first=(1 << 34) - 3)), 1)

    def test_identity_version_and_reserved_fields(self):
        for field, value in dict(magic=0, version=2, bytes=512, operation=3,
                                 session_id=SESSION + 1, generation=GENERATION + 1,
                                 transfer_id=0, request_id=0, reserved=1).items():
            with self.subTest(field=field):
                self.assertEqual(self.decode(descriptor(**{field: value})), 0)
        self.assertEqual(self.decode(descriptor(request_id=(1 << 64) - 1)), 0)
        self.assertEqual(self.decode(descriptor(), transfer=TRANSFER + 1), 0)

    def test_coordinate_bounds_and_overflow(self):
        for field, value in dict(batch=8, layer=40, head_first=40, head_count=0,
                                 token_count=0, batch_count=0,
                                 token_first=(1 << 64) - 1).items():
            with self.subTest(field=field):
                self.assertEqual(self.decode(descriptor(**{field: value})), 0)
        for field in ("batch_count", "head_count", "token_count"):
            with self.subTest(field=field):
                self.assertEqual(self.decode(descriptor(**{field: (1 << 32) - 1})), 0)
        self.assertEqual(self.decode(descriptor(token_first=(1 << 34) - 2)), 0)

    def test_wire_length_and_truncation(self):
        for size in (0, 95, 97):
            self.assertEqual(self.decode(descriptor(), size=size), 0)
        for length in (0, 511, 512, 1024, (1 << 32), (1 << 32) - 512):
            with self.subTest(length=length):
                self.assertEqual(self.decode(descriptor(wire_bytes=length)), 0)
        self.assertEqual(self.decode(descriptor(), packet=512), 0)

    def test_unaligned_input(self):
        source = ctypes.create_string_buffer(b"x" + descriptor())
        output = ctypes.create_string_buffer(96)
        self.assertEqual(self.library.decode(ctypes.byref(source, 1), 96, TRANSFER,
                         struct.unpack_from("<Q", descriptor(), 48)[0], output), 1)

    def test_drain_has_no_coordinate_range(self):
        drain = dict(operation=2, wire_bytes=512, token_first=0, batch=0, layer=0,
                     head_first=0, head_count=0, token_count=0, batch_count=0)
        self.assertEqual(self.decode(descriptor(**drain)), 1)
        for field in ("token_first", "batch", "layer", "head_first", "head_count",
                      "token_count", "batch_count"):
            self.assertEqual(self.decode(descriptor(**(drain | {field: 1}))), 0)

    def test_io_config(self):
        good = [1, 0, 4, 64, 1, 96, 1024]
        for policy in (1, 2):
            values = good.copy()
            values[0] = policy
            output = ctypes.create_string_buffer(32)
            self.assertEqual(self.library.config(CONFIG.pack(*values), 32, 3, 2048, output), 1)
        for index, value in ((0, 0), (0, 3), (1, 1), (2, 0), (3, 3), (4, 0),
                             (4, 2), (5, 95), (6, 0), (6, 2049)):
            with self.subTest(index=index, value=value):
                values = good.copy()
                values[index] = value
                output = ctypes.create_string_buffer(b"\xa5" * 32, 32)
                self.assertEqual(self.library.config(CONFIG.pack(*values), 32, 3, 2048, output), 0)
                self.assertEqual(output.raw, b"\xa5" * 32)
        output = ctypes.create_string_buffer(32)
        self.assertEqual(self.library.config(CONFIG.pack(*good), 32, 1, 2048, output), 0)
        self.assertEqual(self.library.config(CONFIG.pack(*good), 31, 3, 2048, output), 0)

    def test_received_header_must_match_cached_descriptor(self):
        self.assertEqual(self.library.matches(descriptor(), 96, 0), 1)
        for offset in (0, 4, 8, 12, 16, 24, 32, 40, 56, 60, 64, 68, 72, 80, 84):
            with self.subTest(offset=offset):
                self.assertEqual(self.library.matches(descriptor(), offset, 0xffffffff), 0)
        drain = descriptor(operation=2, wire_bytes=512, token_first=0, batch=0, layer=0,
                           head_first=0, head_count=0, token_count=0, batch_count=0)
        self.assertEqual(self.library.matches(drain, 96, 0), 1)
        self.assertEqual(self.library.matches(drain, 48, 1), 0)
        self.assertEqual(self.library.matches(drain, 84, 1), 0)

    def test_null_arguments_leave_output_untouched(self):
        output = ctypes.create_string_buffer(b"\xa5" * 96, 96)
        self.assertEqual(self.library.decode(None, 96, TRANSFER, 512, output), 0)
        self.assertEqual(output.raw, b"\xa5" * 96)
        self.assertEqual(self.library.decode(descriptor(), 96, TRANSFER,
                         struct.unpack_from("<Q", descriptor(), 48)[0], None), 0)
        self.assertEqual(self.library.config(None, 32, 3, 2048, output), 0)
        self.assertEqual(output.raw, b"\xa5" * 96)


if __name__ == "__main__":
    unittest.main()
