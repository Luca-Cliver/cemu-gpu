#include "qemu/osdep.h"
#include "qemu/bitmap.h"
#include "fdm_attention_io.h"
#include "backend/backend.h"
#include "fdm_kv_binding.h"

bool fdm_attention_io_overlaps(MemoryNamespace *memory, uint64_t offset, uint64_t bytes)
{
    for (GSList *entry = memory->attention_inputs; entry; entry = entry->next) {
        FdmAttentionIo *io = entry->data;
        for (unsigned index = 0; index < 2; index++) {
            MemoryRange *range = &io->inputs[index].range;
            if (offset < range->sb + range->len && range->sb < offset + bytes) return true;
        }
    }
    return false;
}

uint16_t fdm_attention_io_bind(NvmeNamespace *ns, MemoryRangeSet *mrs)
{
    if (!ns->ctrl->native_kv || !mrs || mrs->numr != 11 || mrs->in_use ||
        mrs->attention_io || mrs->fdm_kv_binding) return NVME_INVALID_FIELD;
    NvmeNamespace *memory_ns = nvme_find_namespace(ns->ctrl, mrs->mr[0].nsid);
    if (!memory_ns || memory_ns->csi != NVME_CSI_MEMORY ||
        mrs->mr[4].nsid != memory_ns->id) return NVME_INVALID_FIELD;
    for (unsigned index = 0; index < 2; index++) {
        MemoryRange *range = &mrs->mr[index ? 4 : 0];
        if (range->sb % 512 || range->len <= 512 || range->len % 512 ||
            range->len > 16 * 1024 * 1024) return NVME_INVALID_FIELD;
        for (unsigned other = 0; other < mrs->numr; other++) {
            MemoryRange *candidate = &mrs->mr[other];
            if (other != (index ? 4 : 0) && candidate->nsid == range->nsid &&
                candidate->sb < range->sb + range->len && range->sb < candidate->sb + candidate->len)
                return NVME_INVALID_FIELD;
        }
    }
    MemoryNamespace *memory = memory_ns->private;
    g_rw_lock_writer_lock(&memory->fdm_kv_binding_lock);
    for (unsigned index = 0; index < 2; index++) {
        MemoryRange *range = &mrs->mr[index ? 4 : 0];
        if (fdm_kv_range_overlaps(memory->fdm_kv_binding, range->sb, range->len)) {
            g_rw_lock_writer_unlock(&memory->fdm_kv_binding_lock);
            return NVME_INVALID_FIELD;
        }
    }
    for (GSList *entry = memory->attention_inputs; entry; entry = entry->next) {
        FdmAttentionIo *other = entry->data;
        for (unsigned index = 0; index < 2; index++) {
            MemoryRange *range = &mrs->mr[index ? 4 : 0];
            for (unsigned candidate = 0; candidate < 2; candidate++) {
                MemoryRange *existing = &other->inputs[candidate].range;
                if (range->sb < existing->sb + existing->len && existing->sb < range->sb + range->len) {
                    g_rw_lock_writer_unlock(&memory->fdm_kv_binding_lock);
                    return NVME_INVALID_FIELD;
                }
            }
        }
    }
    FdmAttentionIo *io = g_new0(FdmAttentionIo, 1);
    g_mutex_init(&io->lock);
    io->ctrl = ns->ctrl;
    io->memory = memory;
    io->generation = 1;
    for (unsigned index = 0; index < 2; index++) {
        unsigned range = index ? 4 : 0;
        io->inputs[index].range = mrs->mr[range];
        io->inputs[index].coverage = bitmap_new(mrs->mr[range].len / 512);
        /* 控制头属于传输协议，算子仍看到原来的纯向量 MR。 */
        mrs->mr_addr[range] = (uint8_t *)mrs->mr_addr[range] + 512;
        mrs->mr_len[range] -= 512;
    }
    mrs->attention_io = io;
    memory->attention_inputs = g_slist_prepend(memory->attention_inputs, io);
    g_rw_lock_writer_unlock(&memory->fdm_kv_binding_lock);
    return NVME_SUCCESS;
}

void fdm_attention_io_unbind(MemoryRangeSet *mrs)
{
    FdmAttentionIo *io = mrs->attention_io;
    if (!io) return;
    g_rw_lock_writer_lock(&io->memory->fdm_kv_binding_lock);
    io->memory->attention_inputs = g_slist_remove(io->memory->attention_inputs, io);
    g_rw_lock_writer_unlock(&io->memory->fdm_kv_binding_lock);
    for (unsigned index = 0; index < 2; index++) g_free(io->inputs[index].coverage);
    g_mutex_clear(&io->lock);
    g_free(io);
    mrs->attention_io = NULL;
}

uint16_t fdm_attention_io_write(NvmeNamespace *ns, NvmeRequest *req,
                                uint64_t offset, uint32_t bytes, bool *handled)
{
    MemoryNamespace *memory = ns->private;
    *handled = false;
    /* 调用者持有 namespace 生命周期读锁；只有访问本 MRS 才拿它的小锁。 */
    for (GSList *entry = memory->attention_inputs; entry; entry = entry->next) {
        FdmAttentionIo *io = entry->data;
        for (unsigned index = 0; index < 2; index++) {
            FdmAttentionInput *input = &io->inputs[index];
            MemoryRange *range = &input->range;
            if (offset >= range->sb + range->len || offset + bytes <= range->sb) continue;
            *handled = true;
            g_mutex_lock(&io->lock);
            uint16_t status = NVME_INVALID_FIELD | NVME_DNR;
            if (io->failed || req->cmd.cdw13 || req->cmd.cdw14 || req->cmd.cdw15 ||
                !bytes || offset < range->sb || bytes > range->sb + range->len - offset ||
                offset % 512 || bytes % 512) goto failed;
            unsigned first = (offset - range->sb) / 512, count = bytes / 512;
            if (find_next_bit(input->coverage, first + count, first) < first + count) goto failed;
            FDM_IO_STAMP(req, dma_begin);
            int error = dma_write_prp(ns->ctrl, backend_addr(ns->backend, offset), bytes,
                                      le64_to_cpu(req->cmd.dptr.prp1), le64_to_cpu(req->cmd.dptr.prp2));
            FDM_IO_STAMP(req, dma_end);
            if (error) goto failed;
            backend_cuda_mark_host_dirty(ns->backend, backend_addr(ns->backend, offset), bytes);
            bitmap_set(input->coverage, first, count);
            input->received += count;
            req->stat.data_size = bytes;
            req->stat.reqlat += bytes / 2;
            req->stat.expire_time += bytes / 2;
            input->deadline = MAX(input->deadline, req->stat.expire_time);
            if (input->received == range->len / 512) {
                const uint8_t *header = range->addr;
                input->payload = ldq_le_p(header + 16);
                if (ldl_le_p(header) != CEMU_ATTENTION_INPUT_MAGIC || ldl_le_p(header + 4) != 1 ||
                    ldq_le_p(header + 8) != io->generation || ldl_le_p(header + 24) != (index ? 4 : 0) ||
                    ldl_le_p(header + 28) || !input->payload || input->payload > range->len - 512) goto failed;
                input->valid = true;
            }
            req->cqe.n.result = bytes;
            status = NVME_SUCCESS;
            goto done;
failed:
            io->failed = true;
done:
            g_mutex_unlock(&io->lock);
            return status;
        }
    }
    return NVME_SUCCESS;
}

bool fdm_attention_io_begin(FdmAttentionIo *io, uint64_t generation)
{
    if (!io) return generation == 0;
    g_mutex_lock(&io->lock);
    bool valid = !io->failed && !io->active && generation == io->generation;
    if (valid) io->active = true;
    g_mutex_unlock(&io->lock);
    return valid;
}

bool fdm_attention_io_wait(FdmAttentionIo *io, unsigned index, uint64_t bytes, bool *waited)
{
    if (!io) return true;
    int64_t limit = g_get_monotonic_time() + 30000000;
    for (;;) {
        g_mutex_lock(&io->lock);
        FdmAttentionInput *input = &io->inputs[index];
        bool failed = io->failed || !io->active || qatomic_read(&io->ctrl->native_stop);
        if (input->valid && input->payload != bytes) failed = true;
        bool ready = input->valid && clock_ns() >= input->deadline;
        if (g_get_monotonic_time() >= limit) failed = true;
        if (failed) io->failed = true;
        g_mutex_unlock(&io->lock);
        if (failed || ready) return !failed;
        if (waited) *waited = true;
        g_usleep(10);
    }
}

void fdm_attention_io_finish(FdmAttentionIo *io, bool success)
{
    if (!io) return;
    g_mutex_lock(&io->lock);
    if (!success || io->generation == UINT64_MAX) io->failed = true;
    io->active = false;
    io->generation++;
    for (unsigned index = 0; index < 2; index++) {
        FdmAttentionInput *input = &io->inputs[index];
        bitmap_zero(input->coverage, input->range.len / 512);
        input->received = 0;
        input->deadline = 0;
        input->valid = false;
    }
    g_mutex_unlock(&io->lock);
}
