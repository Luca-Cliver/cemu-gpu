from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]


class FdmFragmentTest(unittest.TestCase):
    def compile_fragment(self, extra_flags=()):
        with tempfile.TemporaryDirectory(prefix="fdm-fragment-") as directory:
            executable = Path(directory) / "fragment"
            subprocess.run([
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                *extra_flags,
                "-I", str(ROOT / "hw/femu"),
                str(ROOT / "hw/femu/fdm_kv_fragment.c"),
                str(ROOT / "tests/cemu/instattention/guest/test_fdm_fragment.c"),
                "-o", str(executable),
            ], check=True, timeout=60)
            subprocess.run([str(executable)], check=True, timeout=30)

    def test_fragment_protocol(self):
        self.compile_fragment()

    def test_kernel_abi(self):
        header = ROOT.parent / "linux-cemu/include/uapi/linux/cemu_fdm_fragment.h"
        if not header.is_file():
            self.skipTest("kernel checkout not present")
        self.compile_fragment([f'-DCEMU_FRAGMENT_UAPI_HEADER="{header}"'])

    def test_owned_buffer(self):
        with tempfile.TemporaryDirectory(prefix="fdm-source-") as directory:
            executable = Path(directory) / "source"
            subprocess.run([
                "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                str(ROOT / "tests/cemu/instattention/guest/test_owned_write_buffer.cpp"),
                "-o", str(executable),
            ], check=True, timeout=60)
            subprocess.run([str(executable)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
