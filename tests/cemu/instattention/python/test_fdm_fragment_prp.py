from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
KERNEL = ROOT.parent / "linux-cemu"


def extract_definition(source, pattern):
    match = re.search(pattern, source, re.MULTILINE)
    if match is None:
        raise AssertionError(f"production definition missing: {pattern}")
    begin = source.index("{", match.start())
    depth = 1
    end = begin + 1
    while depth:
        if source[end] == "{":
            depth += 1
        elif source[end] == "}":
            depth -= 1
        end += 1
    return source[match.start():end]


class FdmFragmentPrpTest(unittest.TestCase):
    def run_production_prp_functions(self, sanitize=False):
        pci = KERNEL / "drivers/nvme/host/pci.c"
        if not pci.is_file():
            self.skipTest("kernel checkout not present")
        source = pci.read_text()
        functions = ["nvme_free_prps", "nvme_cemu_is_fragment", "nvme_cemu_free_fragment",
                     "nvme_unmap_data", "nvme_pci_setup_prps", "nvme_cemu_prepare_fragment"]
        with tempfile.TemporaryDirectory(prefix="fdm-fragment-prp-") as directory:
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
typedef uint8_t __u8;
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
            definitions = [extract_definition(source, r"^struct nvme_memory_rw_cmd\s*\{") + ";"]
            definitions.extend(extract_definition(source, rf"^static [\w *]+\b{name}\s*\(")
                               for name in functions)
            (directory / "nvme_fragment_under_test.inc").write_text("\n\n".join(definitions))
            block = (KERNEL / "block/blk-merge.c").read_text()
            block_header = (KERNEL / "block/blk.h").read_text()
            definitions = [extract_definition(block_header, rf"^static [\w *]+\b{name}\s*\(")
                           for name in ("__bvec_gap_to_prev", "bvec_gap_to_prev")]
            definitions.extend(extract_definition(block, rf"^static [\w *]+\b{name}\s*\(")
                               for name in ("get_max_segment_size", "bvec_split_segs"))
            definitions.append(extract_definition(block, r"^struct bio \*bio_split_rw\s*\("))
            (directory / "blk_fragment_under_test.inc").write_text("\n\n".join(definitions))
            executable = directory / "prp"
            flags = (["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
                     if sanitize else ["-O2"])
            subprocess.run([
                "cc", "-std=gnu11", *flags, "-Wall", "-Wextra", "-Werror",
                "-I", str(directory), "-I", str(KERNEL / "include"),
                "-I", str(ROOT / "hw/femu"),
                str(ROOT / "tests/cemu/instattention/guest/test_fdm_fragment_prp.c"),
                str(ROOT / "hw/femu/fdm_kv_fragment.c"), "-o", str(executable),
            ], check=True, timeout=60)
            environment = dict(os.environ)
            if sanitize:
                # ptrace 下 LSAN 不可用；页池的泄漏和重复释放由测试桩单独检查。
                environment["ASAN_OPTIONS"] = "detect_leaks=0"
                environment["UBSAN_OPTIONS"] = "halt_on_error=1"
            subprocess.run([str(executable)], check=True, timeout=30, env=environment)

    def test_production_prp_functions(self):
        self.run_production_prp_functions()

    def test_production_prp_sanitized(self):
        self.run_production_prp_functions(sanitize=True)


if __name__ == "__main__":
    unittest.main()
