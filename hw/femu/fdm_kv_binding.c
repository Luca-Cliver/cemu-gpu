#include "qemu/osdep.h"
#include "fdm_kv_binding.h"
#include "csd/memory.h"
#include "bbssd/bb.h"
#include "backend/backend.h"
#include "fdm_kv_receive.h"
#include "fdm_kv_protocol.h"
#include "fdm_kv_aggregate.h"
#include "fdm_kv_writer.h"
#include "fdm_kv_attention.h"
#include <dlfcn.h>
#include <sys/resource.h>

static void *aggregate_worker(void *opaque);

static void channel_set_lock(void *opaque, bool acquire)
{
    MemoryNamespace *memory = opaque;
    if (acquire) {
        g_mutex_lock(&memory->fdm_kv_lock);
    } else {
        g_mutex_unlock(&memory->fdm_kv_lock);
    }
}

static void *channel_worker(void *opaque)
{
    FDMKV_Binding_t *binding = opaque;
    MemoryNamespace *memory = binding->fdm_ns->private;
    FDMKV_Buffer_t *buffer = binding->buffer;
    uint32_t *indices = g_new(uint32_t, buffer->layout.channel_group_pages);
    g_mutex_lock(&memory->fdm_kv_lock);
    while (!binding->aggregate_stop && !fdm_kv_buffer_failed(buffer)) {
        if (!binding->channel_queue.first) {
            g_cond_wait(&binding->channel_wake, &memory->fdm_kv_lock);
            continue;
        }
        if (!binding->transpose_page_fn(buffer, binding->fragment_progress,
                &binding->channel_queue, indices, channel_set_lock, memory)) {
            qatomic_set(&buffer->failed, 1);
            fdm_kv_async_notify_locked(binding);
            break;
        }
        binding->transposed_pages++;
        if (binding->fdm_ns->backend->cuda_sync) {
            backend_cuda_mark_host_dirty(binding->fdm_ns->backend, buffer, buffer->meta_bytes);
            for (uint32_t stripe = 0; stripe < buffer->layout.channel_group_pages; stripe++) {
                backend_cuda_mark_host_dirty(binding->fdm_ns->backend,
                    fdm_kv_page_data(buffer, indices[stripe]), buffer->layout.geometry.page_bytes);
            }
        }
        if (buffer->staged[indices[0]].ready == FDM_KV_PAGE_READY) {
            fdm_kv_writer_wake(binding);
        }
    }
    g_mutex_unlock(&memory->fdm_kv_lock);
    g_free(indices);
    return NULL;
}

static void join_channel_worker(FDMKV_Binding_t *binding)
{
    if (binding->channel_worker) {
        g_thread_join(binding->channel_worker);
        binding->channel_worker = NULL;
    }
}

static void free_slot_tasks(FDMKV_Binding_t *binding)
{
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        g_mutex_clear(&binding->slot_tasks[index].payload_lock);
        g_free(binding->slot_tasks[index].entries);
    }
    g_free(binding->slot_tasks);
}

static uint64_t io_request_capacity(const FemuCtrl *ctrl)
{
    uint64_t capacity = 0;
    for (uint32_t queue = 1; ctrl->sq && queue <= ctrl->nr_io_queues; queue++) {
        if (ctrl->sq[queue]) {
            capacity += ctrl->sq[queue]->size;
        }
    }
    return capacity;
}

bool fdm_kv_queue_capacity_available(FemuCtrl *ctrl, uint32_t additional)
{
    uint64_t capacity = io_request_capacity(ctrl) + additional;
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        const FDMKV_Binding_t *binding = entry->data;
        if (capacity > binding->ingress_command_capacity) {
            return false;
        }
    }
    return true;
}

static bool valid_range(FemuCtrl *ctrl, const MemoryRange *range,
                        NvmeNamespace **namespace)
{
    if (!range->nsid || range->nsid > ctrl->num_namespaces) {
        return false;
    }
    NvmeNamespace *ns = nvme_find_namespace(ctrl, range->nsid);
    if (!ns || ns->csi != NVME_CSI_MEMORY || !ns->private ||
        !ns->backend || ns->backend->type != FEMU_DRAM_BACKEND ||
        ns->backend->size <= 0 || !ns->backend->logical_space ||
        !range->len || range->sb % 512 || range->len % 512 ||
        range->sb > ns->backend->size ||
        range->len > ns->backend->size - range->sb ||
        range->backend != ns->backend ||
        range->addr != backend_addr(ns->backend, range->sb)) {
        return false;
    }
    *namespace = ns;
    return true;
}

uint16_t fdm_kv_bind(NvmeNamespace *compute_ns, MemoryRangeSet *mrs,
                     const FDMKV_BindFragmentParams_t *descriptor, uint32_t bytes, Program *program)
{
    const FDMKV_BindParams_t *wire = &descriptor->slots.base;
    if (bytes != sizeof(FDMKV_BindFragmentParams_t) ||
        le32_to_cpu(wire->version) != CEMU_FDM_KV_BIND_FRAGMENT_VERSION) {
        return NVME_INVALID_FIELD;
    }
    uint32_t input_slots = le32_to_cpu(descriptor->slots.input_slots);
    uint32_t fragment_commands = 0, fragment_completion = 0;
    uint64_t fragment_window = 0;
    FemuCtrl *ctrl = compute_ns->ctrl;
    NvmeNamespace *meta_ns, *data_ns;
    if (!ctrl->native_kv || !program || !mrs || mrs->numr < 2 ||
        mrs->numr > CEMU_FDM_KV_MAX_DATA_MRS + 1 || !mrs->mr ||
        le32_to_cpu(wire->magic) != CEMU_FDM_KV_BIND_MAGIC ||
        !input_slots || input_slots > CEMU_FDM_KV_MAX_INPUT_SLOTS ||
        le32_to_cpu(descriptor->slots.transfer_protocol) != CEMU_FDM_KV_TRANSFER_FRAGMENT_PROTOCOL) {
        return NVME_INVALID_FIELD;
    }
    fragment_commands = le32_to_cpu(descriptor->max_pending_commands);
    fragment_completion = le32_to_cpu(descriptor->completion_policy);
    fragment_window = le64_to_cpu(descriptor->window_tokens);
    uint64_t bank_write = le64_to_cpu(descriptor->bank_write_bytes);
    if ((bank_write && (bank_write <= 512 || bank_write > INT32_MAX || bank_write % 512 ||
                        input_slots != 2)) ||
        descriptor->reserved ||
        (fragment_completion != FDM_KV_COMPLETE_RECEIVED &&
         fragment_completion != FDM_KV_COMPLETE_CONSUMED) ||
        fragment_commands < input_slots || fragment_commands > 65536 ||
        io_request_capacity(ctrl) > fragment_commands || !fragment_window ||
        le64_to_cpu(wire->input_bytes) > UINT32_MAX ||
        fragment_window > le64_to_cpu(wire->geometry.max_tokens)) {
        return NVME_INVALID_FIELD;
    }
    if (program->state != PROGRAM_STATE_ACTIVATED ||
        program->type != PROGRAM_TYPE_SHARED_LIB || program->target != PROGRAM_TARGET_HOST ||
        program->is_indirect || !program->shared_lib.jit_fn ||
        program->runtime || program->runtime_scale) {
        return NVME_INVALID_PROGRAM_DATA;
    }
    if (le32_to_cpu(wire->batch_pages) > CEMU_NATIVE_INTERNAL_MAX_PAGES) {
        return NVME_INVALID_FIELD;
    }
    if (ctrl->native_inflight) {
        return NVME_CMD_SEQ_ERROR;
    }
    FDMKV_ServiceFunction service_fn = dlsym(program->shared_lib.so_handle, "fdm_kv_aggregate_service_v2");
    FDMKV_FragmentFunction fragment_fn = dlsym(program->shared_lib.so_handle,
        bank_write ? "fdm_kv_aggregate_bank_fragment_v1" : "fdm_kv_aggregate_fragment_v1");
    FDMKV_DeferredFragment deferred = NULL;
    FDMKV_TransposePage transpose = NULL;
    if (!g_strcmp0(g_getenv("CEMU_FDM_DEFER_CHANNEL_K"), "1")) {
        deferred = dlsym(program->shared_lib.so_handle, "fdm_kv_aggregate_deferred_v1");
        transpose = dlsym(program->shared_lib.so_handle, "fdm_kv_transpose_page_v1");
        if (!deferred || !transpose) {
            femu_err("Deferred channel K requires a matching fdm_kv_aggregate.so\n");
            return NVME_INVALID_PROGRAM_DATA;
        }
    }
    if (!service_fn || !fragment_fn) {
        return NVME_INVALID_PROGRAM_DATA;
    }
    if (mrs->in_use || mrs->fdm_kv_binding) {
        return NVME_MR_SET_IN_USE;
    }
    if (!valid_range(ctrl, &mrs->mr[CEMU_FDM_KV_META_MR], &meta_ns) ||
        !valid_range(ctrl, &mrs->mr[CEMU_FDM_KV_DATA_MR], &data_ns) ||
        meta_ns != data_ns) {
        return NVME_INVALID_MEMORY_NS;
    }
    FDMKV_DataSegment_t segments[CEMU_FDM_KV_MAX_DATA_MRS] = {0};
    for (uint32_t index = 1; index < mrs->numr; index++) {
        if (!valid_range(ctrl, &mrs->mr[index], &data_ns) || data_ns != meta_ns) {
            return NVME_INVALID_MEMORY_NS;
        }
        segments[index - 1].address = mrs->mr[index].addr;
        segments[index - 1].bytes = mrs->mr[index].len;
    }
    uint32_t nvm_nsid = le32_to_cpu(wire->nvm_nsid);
    if (!nvm_nsid || nvm_nsid > ctrl->num_namespaces) {
        return NVME_INVALID_NSID | NVME_DNR;
    }
    NvmeNamespace *nvm = nvme_find_namespace(ctrl, nvm_nsid);
    if (!nvm || nvm->csi != NVME_CSI_NVM || !nvm->private) {
        return NVME_INVALID_FIELD;
    }
    NvmNamespace *nvm_state = nvm_ns(nvm);
    MemoryNamespace *fdm_state = meta_ns->private;
    NvmParams *nand = nvm_state->params;
    if (!nand || nand->secsz <= 0 || nand->secs_per_pg <= 0 ||
        nand->nchs <= 0 || nand->pgs_per_blk <= 0 ||
        (uint64_t)nand->secsz * nand->secs_per_pg !=
        le32_to_cpu(wire->geometry.page_bytes)) {
        return NVME_INVALID_FIELD;
    }
    g_rw_lock_writer_lock(&fdm_state->fdm_kv_binding_lock);
    g_mutex_lock(&fdm_state->fdm_kv_lock);
    if (nvm_state->native_tail || nvm_state->fdm_kvbuffer_initialized || nvm_state->fdm_kv_buffer ||
        fdm_state->fdm_kv_binding) {
        g_mutex_unlock(&fdm_state->fdm_kv_lock);
        g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
        return NVME_MR_SET_IN_USE;
    }
    FDMKV_InitParams_t params = {
        .identity = {
            .controller = ctrl->drive_id,
            .namespace_id = nvm->id,
            .session_id = le64_to_cpu(wire->session_id),
            .generation = le64_to_cpu(wire->generation),
        },
        .geometry = {
            .batches = le32_to_cpu(wire->geometry.batches),
            .layers = le32_to_cpu(wire->geometry.layers),
            .heads = le32_to_cpu(wire->geometry.heads),
            .head_dim = le32_to_cpu(wire->geometry.head_dim),
            .max_tokens = le64_to_cpu(wire->geometry.max_tokens),
            .channels_per_page = le32_to_cpu(wire->geometry.channels_per_page),
            .element_bytes = le32_to_cpu(wire->geometry.element_bytes),
            .page_bytes = le32_to_cpu(wire->geometry.page_bytes),
            .reserved = le32_to_cpu(wire->geometry.reserved),
        },
        .meta_addr = mrs->mr[CEMU_FDM_KV_META_MR].addr,
        .meta_bytes = mrs->mr[CEMU_FDM_KV_META_MR].len,
        .data_addr = mrs->mr[CEMU_FDM_KV_DATA_MR].addr,
        .data_bytes = mrs->mr[CEMU_FDM_KV_DATA_MR].len,
        .data_segments = segments,
        .segment_count = mrs->numr - 1,
        .input_bytes = le64_to_cpu(wire->input_bytes),
        .input_slots = input_slots,
        .nand_channels = nand->nchs,
        .block_pages = nand->pgs_per_blk,
        .batch_pages = le32_to_cpu(wire->batch_pages),
        .fragment_window_tokens = fragment_window,
    };
    FDMKV_Binding_t *binding = g_new0(FDMKV_Binding_t, 1);
    const char *timeline = getenv("CEMU_SPARF_AUTONOMOUS_TIMELINE");
    binding->lock_trace.enabled = timeline && *timeline;
    seqlock_init(&binding->lock_trace.sequence);
    if (bank_write) {
        /* 槽按最大原写的最坏拆片数留足片头，但绝不放宽块层单命令限制。 */
        binding->bank_entries = DIV_ROUND_UP(bank_write - 512, 4096ULL);
        params.input_bytes = MAX(params.input_bytes, bank_write - 512 + binding->bank_entries * 512ULL);
    }
    params.fragment_progress = &binding->fragment_progress;
    if (!fdm_kv_buffer_init(&params, &binding->buffer)) {
        g_free(binding);
        g_mutex_unlock(&fdm_state->fdm_kv_lock);
        g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
        return NVME_INVALID_FIELD;
    }
    binding->nvm_ns = nvm;
    binding->fdm_ns = meta_ns;
    binding->mrs = mrs;
    binding->aggregate_program = program;
    binding->aggregate_service_fn = service_fn;
    binding->aggregate_fragment_fn = fragment_fn;
    binding->fragment_completion_policy = fragment_completion;
    binding->input_sb = mrs->mr[CEMU_FDM_KV_DATA_MR].sb;
    binding->input_bytes = le64_to_cpu(wire->input_bytes);
    g_cond_init(&binding->aggregate_wake);
    g_mutex_init(&binding->fragment_rx_lock);
    binding->slot_tasks = g_new0(FDMKV_SlotTask_t, input_slots);
    for (uint32_t index = 0; index < input_slots; index++) {
        g_mutex_init(&binding->slot_tasks[index].payload_lock);
        if (binding->bank_entries) {
            binding->slot_tasks[index].entries = g_new0(FDMKV_BankEntry, binding->bank_entries);
        }
    }
    QTAILQ_INIT(&binding->ingress_requests);
    binding->ingress_command_capacity = fragment_commands;
    if (!fdm_kv_writer_create(binding)) {
        binding->buffer->initialized = 0;
        backend_cuda_mark_host_dirty(meta_ns->backend, params.meta_addr, params.meta_bytes);
        free_slot_tasks(binding);
        g_cond_clear(&binding->aggregate_wake);
        g_mutex_clear(&binding->fragment_rx_lock);
        g_free(binding);
        g_mutex_unlock(&fdm_state->fdm_kv_lock);
        g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
        return NVME_INTERNAL_DEV_ERROR | NVME_DNR;
    }
    mrs->in_use = 1;
    mrs->fdm_kv_binding = binding;
    fdm_state->fdm_kv_binding = binding;
    nvm_state->fdm_kv_buffer = binding->buffer;
    nvm_state->fdm_kvbuffer_initialized = true;
    CemuKvMapStats prior;
    uint64_t deadline;
    nvm_state->finished_experiment = (CemuKvIdentity){0};
    if (bb_native_kv_snapshot(nvm, &prior, &deadline) == CEMU_KV_OK && !prior.tasks) {
        nvm_state->finished_experiment = (CemuKvIdentity){
            .controller = ctrl->drive_id, .namespace_id = nvm->id,
            .task = params.identity.session_id, .generation = params.identity.generation,
        };
    }
    ctrl->fdm_kv_bindings = g_list_prepend(ctrl->fdm_kv_bindings, binding);
    qatomic_inc(&program->jobs_running);
    qatomic_inc(&program->fdm_kv_users);
    g_cond_init(&binding->channel_wake);
    binding->deferred_fragment_fn = deferred;
    binding->transpose_page_fn = transpose;
    if (deferred) {
        binding->channel_worker = g_thread_new("fdm-channel-k", channel_worker, binding);
    }
    binding->aggregate_worker = g_thread_new("fdm-kv-aggregate", aggregate_worker, binding);
    for (uint32_t index = 0; index < binding->buffer->segment_count; index++) {
        FDMKV_DataSegment_t *segment = &binding->buffer->segments[index];
        if (segment->page_count) {
            backend_cuda_mark_host_dirty(meta_ns->backend,
                fdm_kv_page_data(binding->buffer, segment->first_page),
                (uint64_t)segment->page_count * params.geometry.page_bytes);
        }
    }
    backend_cuda_mark_host_dirty(meta_ns->backend, params.meta_addr, params.meta_bytes);
    g_mutex_unlock(&fdm_state->fdm_kv_lock);
    g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
    return NVME_SUCCESS;
}

static bool slots_busy_locked(const FDMKV_Binding_t *binding)
{
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        const FDMKV_InputSlot_t *slot = &binding->buffer->slots[index];
        if (binding->slot_tasks[index].pending || slot->dma_active ||
            (!binding->buffer->failed && slot->state != FDM_KV_SLOT_EMPTY)) {
            return true;
        }
    }
    return false;
}

static bool unbind_buffer(MemoryRangeSet *mrs, bool cancel)
{
    FDMKV_Binding_t *binding = mrs->fdm_kv_binding;
    if (!binding) {
        return true;
    }
    NvmNamespace *nvm_state = nvm_ns(binding->nvm_ns);
    MemoryNamespace *fdm_state = binding->fdm_ns->private;
    g_rw_lock_writer_lock(&fdm_state->fdm_kv_binding_lock);
    g_mutex_lock(&fdm_state->fdm_kv_lock);
    /* cancel 也不能越过新协议的 DMA／命令引用；先由请求清理路径排空。 */
    if (binding->ingress_request_count || qatomic_read(&binding->attention_jobs) ||
        mrs->in_use != 1 || (!cancel && (slots_busy_locked(binding) ||
        binding->buffer->stats.inflight_blocks || binding->buffer->leases ||
        (binding->writer && !binding->buffer->failed &&
         (binding->buffer->stats.staged_pages ||
          binding->buffer->receive->state == FDM_KV_RX_RECEIVING))))) {
        g_mutex_unlock(&fdm_state->fdm_kv_lock);
        g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
        return false;
    }
    qatomic_set(&binding->aggregate_stop, true);
    g_cond_signal(&binding->channel_wake);
    g_cond_broadcast(&binding->aggregate_wake);
    fdm_kv_writer_request_stop(binding);
    g_mutex_unlock(&fdm_state->fdm_kv_lock);
    if (binding->aggregate_worker) {
        g_thread_join(binding->aggregate_worker);
        binding->aggregate_worker = NULL;
    }
    join_channel_worker(binding);
    fdm_kv_writer_join(binding);
    g_mutex_lock(&fdm_state->fdm_kv_lock);
    fdm_kv_writer_free(binding);
    if (cancel || !binding->buffer->sealed || fdm_kv_buffer_failed(binding->buffer)) {
        nvm_state->finished_experiment = (CemuKvIdentity){0};
    }
    FemuCtrl *ctrl = binding->nvm_ns->ctrl;
    nvm_state->fdm_kvbuffer_initialized = false;
    fdm_kv_flush_ingress_log();
    nvm_state->fdm_kv_buffer = NULL;
    fdm_state->fdm_kv_binding = NULL;
    binding->buffer->initialized = 0;
    backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                 sizeof(*binding->buffer));
    mrs->fdm_kv_binding = NULL;
    mrs->in_use = 0;
    ctrl->fdm_kv_bindings = g_list_remove(ctrl->fdm_kv_bindings, binding);
    if (binding->aggregate_program) {
        qatomic_dec(&binding->aggregate_program->fdm_kv_users);
        qatomic_dec(&binding->aggregate_program->jobs_running);
        femu_log("FDM KV non-frozen aggregation: calls=%" PRIu64
                 ", host_ns=%" PRIu64 "; no synthetic runtime\n",
                 binding->aggregate_calls, binding->aggregate_host_ns);
    }
    g_assert(!binding->waiting_attention);
    if (binding->deferred_fragment_fn) {
        femu_log("FDM KV deferred channel K: pages=%" PRIu64 ", fallback_bytes=%" PRIu64 "\n",
                 binding->transposed_pages, binding->channel_fallback_bytes);
    }
    g_cond_clear(&binding->channel_wake);
    free_slot_tasks(binding);
    g_cond_clear(&binding->aggregate_wake);
    g_mutex_clear(&binding->fragment_rx_lock);
    g_free(binding);
    g_mutex_unlock(&fdm_state->fdm_kv_lock);
    g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
    return true;
}

bool fdm_kv_unbind(MemoryRangeSet *mrs)
{
    return unbind_buffer(mrs, false);
}

void fdm_kv_async_notify_locked(FDMKV_Binding_t *binding)
{
    fdm_kv_attention_publish_locked(binding);
    g_cond_broadcast(&binding->aggregate_wake);
}

static FDMKV_ServiceResult aggregate_service_step(void *opaque)
{
    FDMKV_Binding_t *binding = opaque;
    if (qatomic_read(&binding->aggregate_stop)) {
        return FDM_KV_SERVICE_STOP;
    }
    MemoryNamespace *memory = binding->fdm_ns->private;
    g_mutex_lock(&memory->fdm_kv_lock);
    FDMKV_ServiceResult result = fdm_kv_consume_step_locked(binding, clock_ns());
    g_mutex_unlock(&memory->fdm_kv_lock);
    return result;
}

static void aggregate_service_relax(void *opaque, FDMKV_ServiceResult result)
{
    if (result == FDM_KV_SERVICE_IDLE) {
        g_usleep(10);
    } else {
        g_thread_yield();
    }
}

static void *aggregate_worker(void *opaque)
{
    FDMKV_Binding_t *binding = opaque;
    MemoryNamespace *memory = binding->fdm_ns->private;
    FDMKV_ServiceRuntime runtime = {
        .version = CEMU_FDM_KV_SERVICE_VERSION,
        .bytes = sizeof(runtime),
        .opaque = binding,
        .step = aggregate_service_step,
        .relax = aggregate_service_relax,
    };
    int status = binding->aggregate_service_fn(&runtime);
    g_mutex_lock(&memory->fdm_kv_lock);
    g_mutex_lock(&binding->fragment_rx_lock);
    if (status || !binding->aggregate_stop) {
        femu_err("FDM KV persistent service terminated unexpectedly: status=%d\n", status);
        fdm_kv_receive_fail(binding->buffer);
        backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                     binding->buffer->meta_bytes);
        fdm_kv_attention_publish_locked(binding);
    }
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
        if (binding->buffer->slots[index].state != FDM_KV_SLOT_EMPTY) {
            g_mutex_lock(&runtime->payload_lock);
            fdm_kv_slot_fail(binding->buffer, index);
            g_mutex_unlock(&runtime->payload_lock);
        }
        if (runtime->background) {
            runtime->task.status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
            runtime->task.fdm_io_trace.finished_ns = clock_ns();
            fdm_io_trace_background(&runtime->task, runtime->qid);
            runtime->pending = NULL;
            runtime->background = false;
        }
    }
    g_cond_broadcast(&binding->aggregate_wake);
    g_mutex_unlock(&binding->fragment_rx_lock);
    g_mutex_unlock(&memory->fdm_kv_lock);
    return NULL;
}

void fdm_kv_aggregators_stop(FemuCtrl *ctrl)
{
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        MemoryNamespace *memory = binding->fdm_ns->private;
        g_mutex_lock(&memory->fdm_kv_lock);
        qatomic_set(&binding->aggregate_stop, true);
        g_cond_signal(&binding->channel_wake);
        g_cond_broadcast(&binding->aggregate_wake);
        g_mutex_unlock(&memory->fdm_kv_lock);
    }
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        join_channel_worker(binding);
        if (binding->aggregate_worker) {
            g_thread_join(binding->aggregate_worker);
            binding->aggregate_worker = NULL;
        }
    }
}

static bool overlaps(uint64_t offset, uint64_t bytes, const MemoryRange *range)
{
    return bytes && (offset >= range->sb ? offset - range->sb < range->len :
                                          range->sb - offset < bytes);
}

bool fdm_kv_range_overlaps(const FDMKV_Binding_t *binding,
                           uint64_t offset, uint64_t bytes)
{
    if (binding) {
        for (uint32_t index = 0; index < binding->mrs->numr; index++) {
            if (overlaps(offset, bytes, &binding->mrs->mr[index])) {
                return true;
            }
        }
    }
    return false;
}

void fdm_kv_bindings_clear(FemuCtrl *ctrl)
{
    while (ctrl->fdm_kv_bindings) {
        FDMKV_Binding_t *binding = ctrl->fdm_kv_bindings->data;
        bool released = unbind_buffer(binding->mrs, true);
        assert(released);
    }
}
