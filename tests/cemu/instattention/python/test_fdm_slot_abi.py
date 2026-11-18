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

    def test_descriptor_protocol_matches_kernel_and_cpp(self):
        root = Path(__file__).resolve().parents[4]
        definitions = [
            (root / "hw/femu/fdm_kv_buffer_abi.h", "FDMKV_IoConfig_t",
             "FDMKV_AdmissionDescriptor_t", "FDM_KV_COMPLETE_"),
            (root.parent / "linux-cemu/include/uapi/linux/cemu_fdm.h",
             "struct cemu_fdm_io_config", "struct cemu_fdm_admission_descriptor",
             "CEMU_FDM_COMPLETE_"),
        ]
        if not all(header.is_file() for header, *_ in definitions):
            self.skipTest("requires CEMU and linux-cemu source trees")
        config_fields = ("completion_policy", "flags", "max_inflight_packets",
                         "max_pending_commands", "rescue_slots", "descriptor_bytes",
                         "reorder_window_tokens")
        descriptor_fields = ("magic", "version", "bytes", "operation", "session_id",
                             "generation", "transfer_id", "request_id", "wire_bytes",
                             "token_first", "batch", "layer", "head_first", "head_count",
                             "token_count", "batch_count", "reserved")
        constants = ("BIND_IO_VERSION", "TRANSFER_DESCRIPTOR_PROTOCOL", "ADMISSION_MAGIC",
                     "ADMISSION_VERSION", "ADMISSION_BYTES", "BIND_IO_BYTES", "DESCRIPTOR_ADDR_CDW")
        outputs = []
        with tempfile.TemporaryDirectory(prefix="fdm-descriptor-abi-") as directory:
            source = Path(directory) / "check.c"
            binary = Path(directory) / "check"
            for header, config, descriptor, policy in definitions:
                expressions = [f"sizeof({config})", f"sizeof({descriptor})"]
                expressions += [f"offsetof({config}, {field})" for field in config_fields]
                expressions += [f"offsetof({descriptor}, {field})" for field in descriptor_fields]
                expressions += [f"CEMU_FDM_KV_{constant}" for constant in constants]
                expressions += [policy + "RECEIVED", policy + "CONSUMED"]
                prints = "\n".join(f'printf("%llu ", (unsigned long long)({expression}));'
                                   for expression in expressions)
                source.write_text(f'#include "{header}"\n#include <stddef.h>\n#include <stdio.h>\n'
                                  f'int main(void) {{\n{prints}\nreturn 0;\n}}\n')
                for compiler, standard in (("cc", "c11"), ("c++", "c++17")):
                    subprocess.run([compiler, f"-std={standard}", "-Wall", "-Wextra", "-Werror",
                                    str(source), "-o", str(binary)], check=True)
                    outputs.append(subprocess.check_output([str(binary)], text=True))
        self.assertTrue(all(output == outputs[0] for output in outputs))
        self.assertEqual(outputs[0].split()[:2], ["32", "96"])
        self.assertEqual(outputs[0].split()[-2:], ["1", "2"])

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
                    ' sizeof(struct ioctl_create_mrs), sizeof(struct ioctl_fdm_kv_bind),\n'
                    ' offsetof(struct ioctl_fdm_kv_bind, addr),\n'
                    ' (unsigned long)IOCTL_CEMU_CREATE_MRS_PINNED,\n'
                    ' (unsigned long)IOCTL_CEMU_BIND_FDM_KV,\n'
                    ' (unsigned long)IOCTL_CEMU_DELETE_MRS);\n return 0;\n}\n')
                subprocess.run(["cc", "-Wall", "-Werror", str(source), "-o", str(binary)], check=True)
                outputs.append(subprocess.check_output([str(binary)], text=True))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0].split()[:3], ["40", "16", "8"])


if __name__ == "__main__":
    unittest.main()
