from pathlib import Path
import os
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
KERNEL = ROOT.parent / "linux-cemu"


class FdmFragmentRegistrationTest(unittest.TestCase):
    def test_ioctl_and_device_abi(self):
        headers = [ROOT / "tests/cemu/cemu_ioctl.h",
                   KERNEL / "include/uapi/linux/cemu_ioctl.h"]
        if not all(header.is_file() for header in headers):
            self.skipTest("requires CEMU and linux-cemu source trees")
        fields = ("rsid", "pind", "bytes", "addr", "write_bytes", "max_inflight", "reserved")
        expressions = ["sizeof(struct ioctl_fdm_kv_bind_fragment)"]
        expressions += [f"offsetof(struct ioctl_fdm_kv_bind_fragment, {field})" for field in fields]
        expressions += ["IOCTL_CEMU_BIND_FDM_KV_FRAGMENT", "sizeof(struct ioctl_fdm_kv_bind)",
                        "IOCTL_CEMU_BIND_FDM_KV"]
        expected = [32, 0, 2, 4, 8, 16, 24, 28, 0x40204309, 16, 0x40104308]
        with tempfile.TemporaryDirectory(prefix="fdm-fragment-registration-") as directory:
            directory = Path(directory)
            source = directory / "layout.c"
            executable = directory / "layout"
            for header in headers:
                prints = "\n".join(f'printf("%llu ", (unsigned long long)({expression}));'
                                   for expression in expressions)
                source.write_text(f'#include "{header}"\n#include <stddef.h>\n#include <stdio.h>\n'
                                  f'int main(void) {{ {prints} return 0; }}\n')
                for compiler, standard in (("cc", "c11"), ("c++", "c++11")):
                    with self.subTest(header=header.name, compiler=compiler):
                        subprocess.run([compiler, f"-std={standard}", "-Wall", "-Wextra", "-Werror",
                                        str(source), "-o", str(executable)], check=True, timeout=30)
                        output = subprocess.check_output([str(executable)], text=True, timeout=10)
                        self.assertEqual([int(value) for value in output.split()], expected)

            source.write_text(f'''#include "{ROOT / "hw/femu/fdm_kv_buffer_abi.h"}"
#include <stddef.h>
_Static_assert(sizeof(FDMKV_BindFragmentParams_t) == 120, "device bytes");
_Static_assert(offsetof(FDMKV_BindFragmentParams_t, completion_policy) == 88, "policy");
_Static_assert(offsetof(FDMKV_BindFragmentParams_t, max_pending_commands) == 92, "commands");
_Static_assert(offsetof(FDMKV_BindFragmentParams_t, window_tokens) == 96, "window");
_Static_assert(offsetof(FDMKV_BindFragmentParams_t, reserved) == 104, "reserved");
_Static_assert(CEMU_FDM_KV_BIND_FRAGMENT_VERSION == 4, "version");
_Static_assert(CEMU_FDM_KV_TRANSFER_FRAGMENT_PROTOCOL == 3, "protocol");
int main(void) {{ return 0; }}
''')
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", str(source),
                            "-o", str(executable)], check=True, timeout=30)
            subprocess.run([str(executable)], check=True, timeout=10)

    def run_binding(self, sanitize=False):
        source = KERNEL / "drivers/nvme/host/cemu-kv.c"
        if not source.is_file():
            self.skipTest("kernel checkout not present")
        text = source.read_text()
        wire = text[text.index("struct cemu_kv_bind_wire {"):
                    text.index("static struct cemu_pinned_mrs *find_mrs")]
        binding = text[text.index("static int cemu_kv_bind_input("):
                       text.index("int cemu_kv_delete_mrs(")]
        with tempfile.TemporaryDirectory(prefix="fdm-fragment-bind-") as directory:
            directory = Path(directory)
            (directory / "wire.inc").write_text(wire)
            (directory / "binding.inc").write_text(binding)
            executable = directory / "binding"
            flags = (["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
                     if sanitize else ["-O2"])
            subprocess.run(["cc", "-std=gnu11", *flags, "-Wall", "-Wextra", "-Werror",
                            "-I", str(directory), "-idirafter", str(KERNEL / "include/uapi"),
                            str(ROOT / "tests/cemu/instattention/guest/test_fdm_fragment_registration.c"),
                            "-o", str(executable)], check=True, timeout=60)
            environment = dict(os.environ)
            if sanitize:
                environment["ASAN_OPTIONS"] = "detect_leaks=0"
                environment["UBSAN_OPTIONS"] = "halt_on_error=1"
            subprocess.run([str(executable)], check=True, timeout=30, env=environment)

    def test_binding_routing_and_rollback(self):
        self.run_binding()

    def test_binding_sanitized(self):
        self.run_binding(sanitize=True)


if __name__ == "__main__":
    unittest.main()
