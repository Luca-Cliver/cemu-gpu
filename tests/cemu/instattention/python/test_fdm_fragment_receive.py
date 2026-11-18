from pathlib import Path
import os
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]


class FdmFragmentReceiveTest(unittest.TestCase):
    def compile_receive(self, sanitize=False):
        with tempfile.TemporaryDirectory(prefix="fdm-fragment-receive-") as directory:
            build = Path(directory)
            (build / "qemu").mkdir()
            (build / "qemu/osdep.h").write_text(
                "#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
                "#include <stdlib.h>\n#include <string.h>\n"
                "#define MAX(left, right) ((left) > (right) ? (left) : (right))\n"
            )
            (build / "qemu/bswap.h").write_text(
                "#include <endian.h>\n"
                "#define le32_to_cpu(value) le32toh(value)\n"
                "#define le64_to_cpu(value) le64toh(value)\n"
            )
            flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-no-pie"] if sanitize else []
            subprocess.run([
                "cc", "-std=c11", "-D_DEFAULT_SOURCE", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                *flags, "-I", str(build), "-I", str(ROOT / "hw/femu"),
                *(str(ROOT / "hw/femu" / source) for source in (
                    "fdm_kv_receive.c", "fdm_kv_fragment.c", "fdm_kv_ingress.c", "fdm_kv_admission.c")),
                str(ROOT / "tests/cemu/instattention/guest/test_fdm_fragment_receive.c"),
                "-o", str(build / "receive"),
            ], check=True, timeout=60)
            environment = os.environ.copy()
            if sanitize:
                environment["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
                environment["UBSAN_OPTIONS"] = "halt_on_error=1"
            subprocess.run([str(build / "receive")], env=environment, check=True, timeout=30)

    def test_receive(self):
        self.compile_receive()

    def test_receive_sanitized(self):
        self.compile_receive(sanitize=True)


if __name__ == "__main__":
    unittest.main()
