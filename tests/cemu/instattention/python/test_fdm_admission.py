from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]


class FdmAdmissionTest(unittest.TestCase):
    def test_admission_core(self):
        with tempfile.TemporaryDirectory(prefix="fdm-admission-") as directory:
            executable = Path(directory) / "admission"
            subprocess.run([
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-I", str(ROOT / "hw/femu"),
                str(ROOT / "hw/femu/fdm_kv_admission.c"),
                str(ROOT / "tests/cemu/instattention/guest/test_fdm_admission.c"),
                "-o", str(executable),
            ], check=True, timeout=60)
            subprocess.run([str(executable)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
