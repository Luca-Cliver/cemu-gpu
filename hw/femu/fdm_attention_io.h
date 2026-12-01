#ifndef CEMU_FDM_ATTENTION_IO_H
#define CEMU_FDM_ATTENTION_IO_H

#include "csd/compute.h"
#include "csd/memory.h"

#include "fdm_attention_io_abi.h"

typedef struct FdmAttentionInput {
    MemoryRange range;
    unsigned long *coverage;
    uint32_t received;
    uint64_t deadline;
    uint64_t payload;
    bool valid;
} FdmAttentionInput;

typedef struct FdmAttentionIo {
    GMutex lock;
    FemuCtrl *ctrl;
    MemoryNamespace *memory;
    FdmAttentionInput inputs[2];
    uint64_t generation;
    bool active;
    bool failed;
} FdmAttentionIo;

uint16_t fdm_attention_io_bind(NvmeNamespace *ns, MemoryRangeSet *mrs);
void fdm_attention_io_unbind(MemoryRangeSet *mrs);
uint16_t fdm_attention_io_write(NvmeNamespace *ns, NvmeRequest *req,
                                uint64_t offset, uint32_t bytes, bool *handled);
bool fdm_attention_io_begin(FdmAttentionIo *io, uint64_t generation);
bool fdm_attention_io_wait(FdmAttentionIo *io, unsigned input, uint64_t bytes, bool *waited);
void fdm_attention_io_finish(FdmAttentionIo *io, bool success);
bool fdm_attention_io_overlaps(MemoryNamespace *memory, uint64_t offset, uint64_t bytes);

#endif
