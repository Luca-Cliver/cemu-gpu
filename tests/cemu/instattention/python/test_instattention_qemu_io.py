import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
BUILD = Path(os.environ.get("CEMU_QEMU_BUILD_DIR", ROOT / "build")).resolve()


class InstattentionQemuIoTest(unittest.TestCase):
    def test_fdm_kv_layout(self):
        self.run_sources(["hw/femu/fdm_kv_layout.c", "hw/femu/fdm_kv_buffer.c",
                          "tests/cemu/instattention/guest/test_fdm_kv_layout.c"])

    def test_fdm_fragment_receive(self):
        self.run_sources([
            "hw/femu/fdm_kv_fragment.c",
            "hw/femu/fdm_kv_receive.c",
            "tests/cemu/instattention/guest/test_fdm_fragment_receive.c",
        ])

    def test_fdm_fragment_aggregate(self):
        self.run_aggregate_test("test_fdm_fragment_aggregate.c")

    def test_fdm_fragment_aggregate_sanitized(self):
        self.run_aggregate_test("test_fdm_fragment_aggregate.c", sanitize=True)

    def test_decode_copy_sweep(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["make", "-s", "-C", str(ROOT / "tests/cemu/kernel"),
                            f"BUILD_DIR={directory}", "kv-copy-bench", "kv-refresh-probe"], check=True)
            executable = self.build_sources([
                "hw/femu/fdm_kv_layout.c", "hw/femu/fdm_kv_buffer.c",
                "hw/femu/fdm_kv_receive.c", "hw/femu/fdm_kv_fragment.c",
                "tests/cemu/instattention/guest/test_fdm_fragment_aggregate.c",
            ], directory)
            for workers in (0, 1, 2, 4):
                with self.subTest(workers=workers):
                    trace = Path(directory) / f"device-{workers}"
                    subprocess.run([str(executable), f"{directory}/fdm_copy{workers}.so", "copy"],
                                   env=dict(os.environ, CEMU_FDM_IO_TRACE=str(trace)), check=True, timeout=30)
                    if workers:
                        with Path(f"{trace}.17.copy.csv").open() as source:
                            rows = list(csv.DictReader(source))
                        self.assertEqual(len(rows), 48)
                        self.assertEqual(sum(int(row["vectors"]) for row in rows), 32 * 20)
                        self.assertEqual({int(row["threads"]) for row in rows}, {workers})
                        self.assertEqual({int(row["layer"]) for row in rows}, {0})
            trace = Path(directory) / "refresh"
            subprocess.run([str(executable), f"{directory}/fdm_refresh_probe.so", "copy"],
                           env=dict(os.environ, CEMU_FDM_IO_TRACE=str(trace)), check=True, timeout=30)
            with Path(f"{trace}.17.copy.csv").open() as source:
                rows = list(csv.DictReader(source))
            def total(field):
                return sum(int(row[field]) for row in rows)
            self.assertEqual(total("refresh_calls"), 288)
            self.assertEqual(total("refresh_unchanged"), 288)
            for kind in ("token_k", "channel_k", "token_v"):
                self.assertEqual(total(kind + "_lookups"), 10)
                self.assertEqual(total(kind + "_trailing"), 0)
                self.assertEqual(total(kind + "_advanced"), 0)
                self.assertEqual(total(kind + "_tokens"), 0)

    def test_fdm_fragment_pipeline(self):
        self.run_fragment_pipeline(False)

    def test_fdm_fragment_pipeline_sanitized(self):
        self.run_fragment_pipeline(True)

    def run_fragment_pipeline(self, sanitize):
        self.run_aggregate_test("test_fdm_fragment_pipeline.c", [
            "hw/femu/fdm_kv_request.c", "hw/femu/fdm_kv_fragment_request.c",
            "hw/femu/fdm_kv_consume.c",
        ], sanitize=sanitize)

    def run_aggregate_test(self, source, extra_sources=(), sanitize=False):
        with tempfile.TemporaryDirectory(prefix="cemu-fdm-aggregate-") as directory:
            library = Path(directory) / "fdm_kv_aggregate.so"
            flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitize else []
            subprocess.run([
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                *flags,
                str(ROOT / "tests/cemu/kernel/fdm_kv_aggregate.c"),
                str(ROOT / "hw/femu/fdm_kv_layout.c"),
                str(ROOT / "hw/femu/fdm_kv_fragment.c"), "-o", str(library),
            ], check=True, timeout=120)
            executable = self.build_sources([
                "hw/femu/fdm_kv_layout.c",
                "hw/femu/fdm_kv_buffer.c",
                "hw/femu/fdm_kv_receive.c",
                "hw/femu/fdm_kv_fragment.c",
                *extra_sources,
                "tests/cemu/instattention/guest/" + source,
            ], directory, sanitize=sanitize)
            environment = os.environ.copy()
            if sanitize:
                environment["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
                environment["UBSAN_OPTIONS"] = "halt_on_error=1"
            subprocess.run([str(executable), str(library)], env=environment, check=True, timeout=30)

    def test_native_internal_entry(self):
        self.run_sources([
            "hw/femu/bbssd/ftl.c",
            "hw/femu/backend/backend.c",
            "hw/femu/bbssd/instattention_mapping.c",
            "hw/femu/bbssd/instattention_io.c",
            "hw/femu/bbssd/instattention_device.c",
            "hw/femu/bbssd/instattention_buffer.c",
            "tests/cemu/instattention/guest/test_instattention_device_io.c",
        ])

    def test_production_adapters(self):
        self.run_sources([
            "hw/femu/bbssd/ftl.c",
            "hw/femu/backend/backend.c",
            "hw/femu/bbssd/instattention_mapping.c",
            "hw/femu/bbssd/instattention_io.c",
            "tests/cemu/instattention/guest/test_instattention_qemu_io.c",
        ])

    def test_cuda_copy_errors(self):
        self.run_sources([
            "hw/femu/lib/pqueue.c",
            "tests/cemu/instattention/guest/test_cuda_copy_errors.c",
        ])

    def run_sources(self, sources):
        with tempfile.TemporaryDirectory(prefix="cemu-native-qemu-") as directory:
            executable = self.build_sources(sources, directory)
            subprocess.run([str(executable)], check=True, timeout=30)

    def build_sources(self, sources, directory, shared=False, sanitize=False):
        database = BUILD / "compile_commands.json"
        if not database.exists():
            self.skipTest("configure/build QEMU first, or set CEMU_QEMU_BUILD_DIR")
        rows = json.loads(database.read_text())
        row = next(item for item in rows if item["file"].endswith("hw/femu/bbssd/ftl.c"))
        arguments = row.get("arguments") or shlex.split(row["command"])
        flags = []
        position = 1
        while position < len(arguments):
            argument = arguments[position]
            if argument in ("-o", "-MF", "-MQ", "-MT"):
                position += 2
                continue
            if argument not in ("-c", "-MD", "-MMD", row["file"]):
                flags.append(argument)
            position += 1
        objects = []
        sanitize_flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitize else []
        for index, source in enumerate(sources):
            output = Path(directory) / f"source-{index}.o"
            subprocess.run([
                arguments[0], *flags, "-ffunction-sections", "-fdata-sections",
                *sanitize_flags,
                *(["-fPIC", "-fvisibility=hidden" if source.startswith("hw/") else
                   "-fvisibility=default", "-Wno-missing-prototypes"] if shared else []),
                "-c", str(ROOT / source), "-o", str(output),
            ], cwd=row["directory"], check=True, timeout=120)
            objects.append(str(output))
        libraries = shlex.split(subprocess.check_output([
            "pkg-config", "--libs", "glib-2.0", "gthread-2.0",
        ], text=True))
        executable = Path(directory) / ("native.so" if shared else "qemu-io-test")
        subprocess.run([
            arguments[0], "-Wl,--gc-sections", *sanitize_flags,
            *(["-no-pie"] if sanitize and not shared else []),
            *(["-shared"] if shared else []), *objects,
            *libraries, "-ldl", "-pthread", "-lm",
            "-o", str(executable),
        ], check=True, timeout=120)
        return executable


if __name__ == "__main__":
    unittest.main()
