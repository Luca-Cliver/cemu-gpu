from pathlib import Path
import subprocess
import tempfile
import unittest


class FdmSlotAbiTest(unittest.TestCase):
    def test_packet_header_matches_kernel_copy(self):
        root = Path(__file__).resolve().parents[4]
        definitions = [
            (root / "hw/femu/fdm_kv_buffer_abi.h", "FDMKV_AppendHeader_t"),
            (root.parent / "linux-cemu/include/uapi/linux/cemu_fdm.h",
             "struct cemu_fdm_packet_header"),
        ]
        if not all(header.is_file() for header, _ in definitions):
            self.skipTest("requires CEMU and linux-cemu source trees")
        fields = ("magic", "version", "header_bytes", "operation", "session_id",
                  "generation", "request_id", "wire_bytes", "payload_bytes", "batch",
                  "layer", "head_first", "head_count", "token_first", "token_count", "batch_count")
        outputs = []
        with tempfile.TemporaryDirectory(prefix="fdm-packet-abi-") as directory:
            source = Path(directory) / "check.c"
            binary = Path(directory) / "check"
            for header, typename in definitions:
                expressions = [f"sizeof({typename})"]
                expressions += [f"offsetof({typename}, {field})" for field in fields]
                prints = "\n".join(f'printf("%zu ", (size_t)({expression}));'
                                   for expression in expressions)
                source.write_text(f'#include "{header}"\n#include <stddef.h>\n#include <stdio.h>\n'
                                  f'int main(void) {{\n{prints}\nreturn 0;\n}}\n')
                subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", str(source), "-o", str(binary)],
                               check=True)
                outputs.append(subprocess.check_output([str(binary)], text=True))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0].split()[0], "88")

    def test_guest_and_kernel_ioctl_sizes_and_numbers_match(self):
        root = Path(__file__).resolve().parents[4]
        headers = [root / "tests/cemu/cemu_ioctl.h",
                   root.parent / "linux-cemu/include/uapi/linux/cemu_ioctl.h"]
        if not all(path.is_file() for path in headers):
            self.skipTest("requires CEMU and linux-cemu source trees")
        outputs = []
        with tempfile.TemporaryDirectory(prefix="fdm-slot-abi-") as directory:
            source = Path(directory) / "check.c"
            binary = Path(directory) / "check"
            for header in headers:
                source.write_text(
                    f'#include "{header}"\n#include <stddef.h>\n#include <stdio.h>\n'
                    'int main(void) {\n'
                    ' printf("%zu %zu %zu %lu %lu %lu\\n",\n'
                    ' sizeof(struct ioctl_create_mrs), sizeof(struct ioctl_fdm_kv_bind_fragment),\n'
                    ' offsetof(struct ioctl_fdm_kv_bind_fragment, addr),\n'
                    ' (unsigned long)IOCTL_CEMU_CREATE_MRS_PINNED,\n'
                    ' (unsigned long)IOCTL_CEMU_BIND_FDM_KV_FRAGMENT,\n'
                    ' (unsigned long)IOCTL_CEMU_DELETE_MRS);\n return 0;\n}\n')
                subprocess.run(["cc", "-Wall", "-Werror", str(source), "-o", str(binary)], check=True)
                outputs.append(subprocess.check_output([str(binary)], text=True))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0].split()[:3], ["40", "32", "8"])


if __name__ == "__main__":
    unittest.main()
