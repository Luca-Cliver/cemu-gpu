from pathlib import Path
import os
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
KERNEL = ROOT.parent / "linux-cemu"


class FdmFragmentWriteTest(unittest.TestCase):
    def run_write_functions(self, sanitize=False):
        source = KERNEL / "fs/fdmfs/fragment.c"
        if not source.is_file():
            self.skipTest("kernel checkout not present")
        with tempfile.TemporaryDirectory(prefix="fdm-fragment-write-") as directory:
            directory = Path(directory)
            shim = directory / "linux"
            (shim / "byteorder").mkdir(parents=True)
            (shim / "types.h").write_text('''
#ifndef TEST_LINUX_TYPES_H
#define TEST_LINUX_TYPES_H
#include <stdint.h>
#include <stdbool.h>
typedef uint64_t u64, __le64;
typedef uint32_t u32, __le32;
typedef uint8_t u8, __u8;
#endif
''')
            (shim / "string.h").write_text('#include <string.h>\n')
            (shim / "byteorder/generic.h").write_text('''
#include <endian.h>
#define cpu_to_le32(value) htole32(value)
#define cpu_to_le64(value) htole64(value)
#define le32_to_cpu(value) le32toh(value)
#define le64_to_cpu(value) le64toh(value)
''')
            definitions = "\n".join(line for line in source.read_text().splitlines()
                                    if not line.startswith("#include"))
            (directory / "fdmfs_fragment_under_test.inc").write_text(definitions)
            executable = directory / "write"
            flags = (["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
                     if sanitize else ["-O2"])
            subprocess.run([
                "cc", "-std=gnu11", *flags, "-Wall", "-Wextra", "-Werror",
                "-I", str(directory), "-I", str(KERNEL / "include"),
                str(ROOT / "tests/cemu/instattention/guest/test_fdm_fragment_write.c"),
                "-o", str(executable),
            ], check=True, timeout=60)
            environment = dict(os.environ)
            if sanitize:
                environment["ASAN_OPTIONS"] = "detect_leaks=0"
                environment["UBSAN_OPTIONS"] = "halt_on_error=1"
            subprocess.run([str(executable)], check=True, timeout=30, env=environment)

    def test_original_write_lifecycle(self):
        self.run_write_functions()

    def test_original_write_sanitized(self):
        self.run_write_functions(sanitize=True)


if __name__ == "__main__":
    unittest.main()
