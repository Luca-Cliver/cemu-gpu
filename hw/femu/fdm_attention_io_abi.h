#ifndef CEMU_FDM_ATTENTION_IO_ABI_H
#define CEMU_FDM_ATTENTION_IO_ABI_H
#include <stdint.h>
#define CEMU_ATTENTION_INPUT_SELECTOR 3U
#define CEMU_ATTENTION_INPUT_MAGIC 0x31494146U
#define CEMU_ATTENTION_INPUT_PREFIX 512U
typedef struct FdmAttentionInputHeader {
    uint32_t magic, version;
    uint64_t generation, payload_bytes;
    uint32_t range, reserved;
} FdmAttentionInputHeader;
#endif
