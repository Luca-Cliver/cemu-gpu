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
        if ((binding->ingress || binding->fragment_progress) &&
            capacity > binding->ingress_command_capacity) {
            return false;
        }
    }
    return true;
}

/* 字节解码与实际 memory-write 命令布局必须一致，不能误用 MPTR。 */
static_assert(sizeof(NvmeMemoryWriteCmd) == 64, "KV ingress command size");
static_assert(offsetof(NvmeMemoryWriteCmd, rsvd2) == 8, "KV descriptor CDW2/3");
static_assert(offsetof(NvmeMemoryWriteCmd, sb) == 40, "KV fragment address");
static_assert(offsetof(NvmeMemoryWriteCmd, wl) == 48, "KV fragment bytes");
static_assert(offsetof(NvmeMemoryWriteCmd, rsvd13) == 52, "KV transfer identity");
static_assert(NVME_CMD_MEMORY_WRITE == 0x05, "KV ingress opcode");

bool fdm_kv_ingress_prepare_locked(FDMKV_Binding_t *binding,
    uint32_t packets, uint32_t commands, uint32_t identity_window, size_t memory_budget)
{
    if (!binding || !binding->buffer || !binding->fdm_ns || binding->ingress ||
        !binding->buffer->initialized || binding->buffer->failed ||
        binding->buffer->draining || binding->buffer->sealed ||
        binding->buffer->input_slots < 2 || !binding->buffer->slots ||
        binding->input_bytes > UINT32_MAX || binding->aggregate_stop ||
        binding->aggregate_active || binding->pending_write || binding->aggregate_worker ||
        !binding->reorder || !binding->slot_tasks || !binding->aggregate_program ||
        !binding->aggregate_service_fn ||
        !binding->async_aggregate ||
        binding->buffer->last_transfer_id || binding->buffer->stats.append_commands) {
        return false;
    }
    for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
        if (binding->buffer->slots[index].state != FDM_KV_SLOT_EMPTY ||
            binding->buffer->slots[index].dma_active) {
            return false;
        }
    }
    FDMKV_AdmissionConfig config = {
        .identity = binding->buffer->identity,
        .geometry = binding->buffer->layout.geometry,
        .packets = packets,
        .commands = commands,
        .normal_slots = binding->buffer->input_slots - 1,
        .identity_window = identity_window,
        .max_packet_bytes = binding->input_bytes,
        .memory_budget = memory_budget,
    };
    FDMKV_ReorderFunction aggregate = dlsym(binding->aggregate_program->shared_lib.so_handle,
                                            "fdm_kv_aggregate_reorder_profile_v1");
    FDMKV_RescueFunction rescue = dlsym(binding->aggregate_program->shared_lib.so_handle,
                                        "fdm_kv_rescue_reserve_v1");
    if (!aggregate || !rescue) {
        return false;
    }
    /* 所有对象在发布 binding 和启动常驻消费者之前一次性准备。 */
    binding->ingress = fdm_kv_ingress_create(&config, binding->fdm_ns->id,
                                            binding->input_sb);
    if (binding->ingress) {
        QTAILQ_INIT(&binding->ingress_requests);
        binding->ingress_command_capacity = commands;
        binding->aggregate_reorder_fn = aggregate;
        binding->rescue_reserve_fn = rescue;
        /* 新模式常驻扫描槽状态，不再依赖旧同步路径的 background task 通知。 */
        qatomic_set(&binding->aggregate_active, true);
    }
    return binding->ingress != NULL;
}

static bool ingress_read_descriptor(void *opaque, uint64_t address,
                                     void *destination, size_t bytes)
{
    FemuCtrl *ctrl = opaque;
    /* 描述由 Guest 内核 DMA 映射到主存；直接读取连续 96 字节并检查总线错误。 */
    return pci_dma_read(&ctrl->parent_obj, address, destination, bytes) == MEMTX_OK;
}

FDMKV_IngressStep fdm_kv_ingress_step_locked(FDMKV_Binding_t *binding,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *granted)
{
    if (!binding || !binding->ingress || !granted) {
        return FDM_KV_INGRESS_FAILED;
    }
    if (binding->aggregate_stop || binding->buffer->failed) {
        fdm_kv_admission_fail(fdm_kv_ingress_admission(binding->ingress));
        return FDM_KV_INGRESS_FAILED;
    }
    FDMKV_IngressStep result = fdm_kv_ingress_step(binding->ingress,
        ingress_read_descriptor, binding->fdm_ns->ctrl, eligible, opaque, granted);
    if (result == FDM_KV_INGRESS_FAILED) {
        /* 描述错误属于会话错误；唤醒既有等待者，但不能据此提前释放请求。 */
        binding->buffer->failed = 1;
        backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                     sizeof(*binding->buffer));
        g_cond_broadcast(&binding->aggregate_wake);
    }
    return result;
}

static uint64_t aggregate_profile_clock(void)
{
    return qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
}

static bool ingress_read_payload(void *opaque, const FDMKV_AdmissionCommand *command,
                                 uint8_t *destination, uint64_t *ready_ns)
{
    FDMKV_Binding_t *binding = opaque;
    NvmeRequest *request = command->request;
    if (!request || request->ns != binding->fdm_ns) {
        return false;
    }
    const NvmeMemoryWriteCmd *wire = (const NvmeMemoryWriteCmd *)&request->cmd;
    if (le32_to_cpu(wire->wl) != command->bytes ||
        le64_to_cpu(wire->sb) < binding->input_sb ||
        le64_to_cpu(wire->sb) - binding->input_sb != command->offset) {
        return false;
    }
    FDM_IO_STAMP(request, dma_begin);
    int status = dma_write_prp(binding->fdm_ns->ctrl, destination, command->bytes,
                                le64_to_cpu(wire->prp1), le64_to_cpu(wire->prp2));
    FDM_IO_STAMP(request, dma_end);
    /* 失败也可能已经写入部分字节；标脏但不发布接收位图。 */
    backend_cuda_mark_host_dirty(binding->fdm_ns->backend, destination, command->bytes);
    if (status) {
        request->status = NVME_DATA_TRAS_ERROR | NVME_DNR;
        return false;
    }
    uint64_t start = MAX((uint64_t)clock_ns(), request->stat.expire_time);
    if (start > INT64_MAX - command->bytes / 2) {
        request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
        return false;
    }
    /* 等待准入期间不能提前消耗尚未发生的 FDM 传输模型时间。 */
    *ready_ns = start + command->bytes / 2;
    request->stat.pcie_lat = 0;
    request->stat.data_size = command->bytes;
    request->stat.expire_time = *ready_ns;
    request->stat.reqlat = *ready_ns - request->stat.stime;
    return true;
}

FDMKV_ReceiveResult fdm_kv_ingress_receive_locked(FDMKV_Binding_t *binding,
    uint64_t transfer_id, FDMKV_AdmissionCommand *completed)
{
    if (completed) {
        *completed = (FDMKV_AdmissionCommand){0};
    }
    if (!binding || !binding->ingress || binding->aggregate_stop || !completed) {
        return FDM_KV_RECEIVE_INVALID;
    }
    FDMKV_ReceiveResult result = fdm_kv_ingress_receive(binding->ingress, binding->buffer,
        transfer_id, ingress_read_payload, binding, completed);
    if (completed->handle) {
        NvmeRequest *request = completed->request;
        if (result == FDM_KV_RECEIVE_INVALID) {
            if (request->status == NVME_SUCCESS) {
                request->status = NVME_INVALID_FIELD | NVME_DNR;
            }
            request->cqe.n.result = 0;
        } else {
            request->cqe.n.result = completed->bytes;
            if (result == FDM_KV_RECEIVE_READY) {
                request->stat.expire_time = MAX(request->stat.expire_time,
                    binding->buffer->slots[completed->slot].receive->max_write_ready_ns);
                request->stat.reqlat = request->stat.expire_time - request->stat.stime;
            }
        }
        if (request->fdm_io_trace.enabled) {
            request->fdm_io_trace.input = true;
            request->fdm_io_trace.session = binding->buffer->identity.session_id;
            request->fdm_io_trace.model_ready = request->stat.expire_time;
        }
        backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                     binding->buffer->meta_bytes);
    }
    if (binding->buffer->failed) {
        g_cond_broadcast(&binding->aggregate_wake);
    }
    /* 接收完成不等于消费完成；这里不 complete(handle)，也不排入 NVMe CQ。 */
    return result;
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
                     const FDMKV_BindSlotsParams_t *descriptor, uint32_t bytes, Program *program)
{
    const FDMKV_BindParams_t *wire = &descriptor->base;
    bool fragments = bytes == sizeof(FDMKV_BindFragmentParams_t) &&
        le32_to_cpu(wire->version) == CEMU_FDM_KV_BIND_FRAGMENT_VERSION;
    bool unordered = bytes == sizeof(FDMKV_BindIoParams_t) &&
        le32_to_cpu(wire->version) == CEMU_FDM_KV_BIND_IO_VERSION;
    bool multislot = fragments || unordered || (bytes == sizeof(*descriptor) &&
        le32_to_cpu(wire->version) == CEMU_FDM_KV_BIND_SLOTS_VERSION);
    uint32_t input_slots = multislot ? le32_to_cpu(descriptor->input_slots) : 0;
    FDMKV_IoConfig_t io = {0};
    const FDMKV_BindFragmentParams_t *fragment_wire = (const void *)descriptor;
    uint32_t fragment_commands = 0, fragment_completion = 0;
    uint64_t fragment_window = 0;
    FemuCtrl *ctrl = compute_ns->ctrl;
    NvmeNamespace *meta_ns, *data_ns;
    if (ctrl->native_kv != (program != NULL) || !mrs || mrs->numr < 2 ||
        mrs->numr > CEMU_FDM_KV_MAX_DATA_MRS + 1 || !mrs->mr ||
        le32_to_cpu(wire->magic) != CEMU_FDM_KV_BIND_MAGIC ||
        (!multislot && (bytes != sizeof(*wire) ||
                       le32_to_cpu(wire->version) != CEMU_FDM_KV_BIND_VERSION)) ||
        (multislot && (!input_slots || input_slots > CEMU_FDM_KV_MAX_INPUT_SLOTS ||
                      le32_to_cpu(descriptor->transfer_protocol) != (fragments ?
                        CEMU_FDM_KV_TRANSFER_FRAGMENT_PROTOCOL : unordered ?
                        CEMU_FDM_KV_TRANSFER_DESCRIPTOR_PROTOCOL : CEMU_FDM_KV_TRANSFER_PROTOCOL)))) {
        return NVME_INVALID_FIELD;
    }
    if (fragments) {
        fragment_commands = le32_to_cpu(fragment_wire->max_pending_commands);
        fragment_completion = le32_to_cpu(fragment_wire->completion_policy);
        fragment_window = le64_to_cpu(fragment_wire->window_tokens);
        if (!program || fragment_wire->reserved[0] || fragment_wire->reserved[1] ||
            (fragment_completion != FDM_KV_COMPLETE_RECEIVED &&
             fragment_completion != FDM_KV_COMPLETE_CONSUMED) ||
            fragment_commands < input_slots || fragment_commands > 65536 ||
            io_request_capacity(ctrl) > fragment_commands || !fragment_window ||
            le64_to_cpu(wire->input_bytes) > UINT32_MAX ||
            fragment_window > le64_to_cpu(wire->geometry.max_tokens)) {
            return NVME_INVALID_FIELD;
        }
    }
    if (unordered) {
        const FDMKV_BindIoParams_t *extended = (const void *)descriptor;
        /* v1/v2 保持接收完成语义；v3 目前只实现消费完成策略，不能静默降级。 */
        if (!program || !fdm_kv_io_config_decode(&extended->io, sizeof(extended->io),
                input_slots, le64_to_cpu(wire->geometry.max_tokens), &io) ||
            io.completion_policy != FDM_KV_COMPLETE_CONSUMED ||
            io.max_inflight_packets < input_slots ||
            io.max_inflight_packets > 4096 || io.max_pending_commands > 65536 ||
            io_request_capacity(ctrl) > io.max_pending_commands) {
            return NVME_INVALID_FIELD;
        }
    }
    if (program && (program->state != PROGRAM_STATE_ACTIVATED ||
        program->type != PROGRAM_TYPE_SHARED_LIB || program->target != PROGRAM_TARGET_HOST ||
        program->is_indirect || !program->shared_lib.jit_fn ||
        program->runtime || program->runtime_scale)) {
        return NVME_INVALID_PROGRAM_DATA;
    }
    if (program && (le32_to_cpu(wire->batch_pages) > CEMU_NATIVE_INTERNAL_MAX_PAGES)) {
        return NVME_INVALID_FIELD;
    }
    if (program && ctrl->native_inflight) {
        return NVME_CMD_SEQ_ERROR;
    }
    const char *mode = g_getenv("CEMU_FDM_AGGREGATE_MODE");
    bool polling = g_strcmp0(mode, "poll") == 0;
    if (multislot && !polling) {
        return NVME_INVALID_FIELD;
    }
    FDMKV_ServiceFunction service_fn = NULL;
    if (mode && *mode && !polling && strcmp(mode, "notify")) {
        femu_err("CEMU_FDM_AGGREGATE_MODE must be notify or poll\n");
        return NVME_INVALID_FIELD;
    }
    if (polling) {
        if (!program || g_strcmp0(g_getenv("CEMU_FDM_ASYNC_AGGREGATE"), "1")) {
            femu_err("poll aggregation requires an operator and CEMU_FDM_ASYNC_AGGREGATE=1\n");
            return NVME_INVALID_FIELD;
        }
        service_fn = dlsym(program->shared_lib.so_handle, "fdm_kv_aggregate_service_v1");
        if (!service_fn) {
            femu_err("poll aggregation requires rebuilt fdm_kv_aggregate.so with service v1\n");
            return NVME_INVALID_PROGRAM_DATA;
        }
    }
    FDMKV_ProfileFunction profile_fn = NULL;
    FDMKV_FragmentFunction fragment_fn = NULL;
    if (fragments) {
        fragment_fn = dlsym(program->shared_lib.so_handle, "fdm_kv_aggregate_fragment_v1");
        if (!fragment_fn) {
            return NVME_INVALID_PROGRAM_DATA;
        }
    }
    if (program && g_strcmp0(g_getenv("CEMU_FDM_AGGREGATE_PROFILE"), "1") == 0) {
        const char *trace = g_getenv("CEMU_FDM_IO_TRACE");
        profile_fn = dlsym(program->shared_lib.so_handle, "fdm_kv_aggregate_profile_v1");
        if (!trace || !*trace || !profile_fn) {
            femu_err("aggregate profiling requires CEMU_FDM_IO_TRACE and rebuilt fdm_kv_aggregate.so\n");
            return NVME_INVALID_PROGRAM_DATA;
        }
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
        .reorder_window_tokens = io.reorder_window_tokens,
        .fragment_window_tokens = fragment_window,
    };
    FDMKV_Binding_t *binding = g_new0(FDMKV_Binding_t, 1);
    params.reorder = unordered ? &binding->reorder : NULL;
    params.fragment_progress = fragments ? &binding->fragment_progress : NULL;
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
    binding->aggregate_profile_fn = profile_fn;
    binding->aggregate_service_fn = service_fn;
    binding->aggregate_fragment_fn = fragment_fn;
    binding->fragment_completion_policy = fragment_completion;
    binding->input_sb = mrs->mr[CEMU_FDM_KV_DATA_MR].sb;
    binding->input_bytes = params.input_bytes;
    binding->async_aggregate = program && g_strcmp0(g_getenv("CEMU_FDM_ASYNC_AGGREGATE"), "1") == 0;
    g_cond_init(&binding->aggregate_wake);
    g_mutex_init(&binding->fragment_rx_lock);
    if (binding->async_aggregate) {
        if (input_slots) {
            binding->slot_tasks = g_new0(FDMKV_SlotTask_t, input_slots);
        } else {
            binding->aggregate_request = g_new0(NvmeRequest, 1);
        }
    }
    bool prepared = !unordered || fdm_kv_ingress_prepare_locked(binding,
        io.max_inflight_packets, io.max_pending_commands, io.max_pending_commands,
        64 * 1024 * 1024);
    if (fragments) {
        QTAILQ_INIT(&binding->ingress_requests);
        binding->ingress_command_capacity = fragment_commands;
        qatomic_set(&binding->aggregate_active, true);
    }
    if (!prepared || (program && !fdm_kv_writer_create(binding))) {
        binding->buffer->initialized = 0;
        backend_cuda_mark_host_dirty(meta_ns->backend, params.meta_addr, params.meta_bytes);
        bool released = fdm_kv_ingress_destroy(binding->ingress);
        g_assert(released);
        g_free(binding->slot_tasks);
        g_free(binding->aggregate_request);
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
    ctrl->fdm_kv_bindings = g_list_prepend(ctrl->fdm_kv_bindings, binding);
    if (program) {
        qatomic_inc(&program->jobs_running);
        qatomic_inc(&program->fdm_kv_users);
    }
    if (binding->async_aggregate) {
        binding->aggregate_worker = g_thread_new("fdm-kv-aggregate", aggregate_worker, binding);
        femu_log("FDM KV aggregation mode=%s, input_slots=%u, idle_poll_us=%u\n",
                 service_fn ? "poll-service-v1" : "notify", input_slots ? input_slots : 1,
                 service_fn ? 10 : 0);
    }
    backend_cuda_mark_host_dirty(meta_ns->backend, params.meta_addr, params.meta_bytes);
    g_mutex_unlock(&fdm_state->fdm_kv_lock);
    g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
    return NVME_SUCCESS;
}

static void select_slot_locked(FDMKV_Binding_t *binding, uint32_t index)
{
    FDMKV_InputSlot_t *slot = &binding->buffer->slots[index];
    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
    binding->buffer->active_slot = index;
    binding->buffer->input = slot->input;
    binding->buffer->receive = slot->receive;
    binding->pending_write = runtime->pending;
    binding->aggregate_request = &runtime->task;
    binding->aggregate_qid = runtime->qid;
}

static void save_slot_locked(FDMKV_Binding_t *binding, uint32_t index)
{
    FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
    runtime->pending = binding->pending_write;
    runtime->qid = binding->aggregate_qid;
    runtime->background = runtime->pending == &runtime->task;
    bool active = false;
    for (uint32_t slot = 0; slot < binding->buffer->input_slots; slot++) {
        active |= binding->slot_tasks[slot].background;
    }
    qatomic_set(&binding->aggregate_active, active);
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
    FDMKV_AdmissionStats admission = fdm_kv_admission_stats(
        fdm_kv_ingress_admission(binding->ingress));
    if (admission.packets || admission.commands || binding->ingress_request_count || mrs->in_use != 1 || (!cancel && (slots_busy_locked(binding) ||
        binding->pending_write || (!binding->ingress && !binding->fragment_progress && binding->aggregate_active) ||
        binding->buffer->stats.inflight_blocks || binding->buffer->leases ||
        (binding->writer && !binding->buffer->failed &&
         (binding->buffer->stats.staged_pages ||
          binding->buffer->receive->state == FDM_KV_RX_RECEIVING))))) {
        g_mutex_unlock(&fdm_state->fdm_kv_lock);
        g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
        return false;
    }
    qatomic_set(&binding->aggregate_stop, true);
    g_cond_broadcast(&binding->aggregate_wake);
    fdm_kv_writer_request_stop(binding);
    g_mutex_unlock(&fdm_state->fdm_kv_lock);
    if (binding->aggregate_worker) {
        g_thread_join(binding->aggregate_worker);
        binding->aggregate_worker = NULL;
    }
    fdm_kv_writer_join(binding);
    g_mutex_lock(&fdm_state->fdm_kv_lock);
    fdm_kv_writer_free(binding);
    FemuCtrl *ctrl = binding->nvm_ns->ctrl;
    if (binding->pending_write) {
        fdm_kv_receive_fail(binding->buffer);
        binding->pending_write = NULL;
    }
    nvm_state->fdm_kvbuffer_initialized = false;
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
    if (binding->slot_tasks) {
        g_free(binding->slot_tasks);
    } else {
        g_free(binding->aggregate_request);
    }
    g_cond_clear(&binding->aggregate_wake);
    g_mutex_clear(&binding->fragment_rx_lock);
    bool ingress_released = fdm_kv_ingress_destroy(binding->ingress);
    g_assert(ingress_released);
    g_free(binding);
    g_mutex_unlock(&fdm_state->fdm_kv_lock);
    g_rw_lock_writer_unlock(&fdm_state->fdm_kv_binding_lock);
    return true;
}

bool fdm_kv_unbind(MemoryRangeSet *mrs)
{
    return unbind_buffer(mrs, false);
}

static bool complete_write_locked(NvmeRequest *request, FDMKV_ProfileFunction service_step)
{
    MemoryNamespace *memory = request->ns->private;
    FDMKV_Binding_t *binding = memory->fdm_kv_binding;
    uint32_t slot_index = binding ? binding->buffer->active_slot : 0;
    uint64_t result = FDM_KV_AGGREGATE_INVALID;
    if (!binding || binding->pending_write != request || !binding->aggregate_program) {
        request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
        goto done;
    }
    uint64_t now = clock_ns();
    if (now < binding->buffer->receive->max_write_ready_ns) {
        if (request->fdm_io_trace.enabled) {
            request->fdm_io_trace.retry = FDM_IO_RETRY_MODEL;
        }
        request->stat.expire_time = binding->buffer->receive->max_write_ready_ns;
        return false;
    }
    if (binding->buffer->failed) {
        request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
        goto finish;
    }
    if (binding->async_aggregate && request != binding->aggregate_request &&
        binding->buffer->receive->header.operation == FDM_KV_OP_APPEND) {
        const FDMKV_AppendHeader_t *header = &binding->buffer->receive->header;
        const FDMKV_Geometry_t *geometry = &binding->buffer->layout.geometry;
        uint32_t batches = header->version == CEMU_FDM_KV_LAYER_PACKET_VERSION ? header->batch_count : 1;
        for (uint32_t batch = header->batch;
             !binding->slot_tasks && batch < header->batch + batches; batch++) {
            for (uint32_t head = header->head_first; head < header->head_first + header->head_count; head++) {
                uint64_t index = ((uint64_t)batch * geometry->layers + header->layer) * geometry->heads + head;
                if (binding->buffer->head_states[index].accepted != header->token_first) {
                    request->status = NVME_INVALID_FIELD | NVME_DNR;
                    goto finish;
                }
            }
        }
        if (binding->slot_tasks && !fdm_kv_slot_publish(binding->buffer, slot_index, now)) {
            request->status = NVME_INVALID_FIELD | NVME_DNR;
            goto finish;
        }
        NvmeRequest *task = binding->aggregate_request;
        memset(task, 0, sizeof(*task));
        task->ns = request->ns;
        task->cmd = request->cmd;
        task->stat = request->stat;
        task->fdm_kv_pending = true;
        task->fdm_io_trace = (FdmIoTrace){
            .enabled = request->fdm_io_trace.enabled, .background = true, .async_aggregate = true,
            .session = binding->buffer->identity.session_id, .packet_id = header->request_id,
            .token_first = header->token_first, .operation = header->operation, .accepted_ns = now,
            .packet_bytes = header->wire_bytes,
        };
        binding->aggregate_qid = request->sq->sqid;
        binding->pending_write = task;
        qatomic_set(&binding->aggregate_active, true);
        request->fdm_kv_pending = false;
        request->fdm_io_trace.async_aggregate = true;
        request->fdm_io_trace.accepted_ns = now;
        if (!binding->aggregate_service_fn) {
            g_cond_signal(&binding->aggregate_wake);
        }
        return true;
    }
    if (binding->buffer->receive->header.operation == FDM_KV_OP_DRAIN) {
        if (binding->buffer->leases) {
            if (request->fdm_io_trace.enabled) {
                request->fdm_io_trace.busy_retries++;
                request->fdm_io_trace.retry = FDM_IO_RETRY_BUSY;
            }
            goto retry;
        }
        if (!fdm_kv_writer_drain(binding)) {
            request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
            goto finish;
        }
        if (!binding->buffer->sealed) {
            if (request->fdm_io_trace.enabled) {
                request->fdm_io_trace.retry = FDM_IO_RETRY_DRAIN;
            }
            goto retry;
        }
        binding->buffer->receive->state = FDM_KV_RX_AGGREGATED;
        result = FDM_KV_AGGREGATE_OK;
        goto release;
    }
    for (uint32_t index = 0; index < binding->mrs->numr; index++) {
        MemoryRange *range = &binding->mrs->mr[index];
        if (backend_cuda_prepare_host(range->backend, range->addr, range->len)) {
            request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
            goto finish;
        }
    }
    struct ubpf_jit_args arguments = {
        .numr = binding->mrs->numr,
        .mr_addr = binding->mrs->mr_addr,
        .mr_len = binding->mrs->mr_len,
        .cparam1 = CEMU_FDM_KV_AGGREGATE_COMMAND,
        .cparam2 = clock_ns(),
    };
    /* Probe outside the operator's Host timer, only with detailed profiling.
     * CPU time and fault/switch deltas distinguish execution from preemption;
     * they do not identify cache misses or time spent in a particular stage. */
    struct rusage usage_before, usage_after;
    struct timespec cpu_before, cpu_after;
    int cpu_begin = -1;
    if (binding->aggregate_profile_fn && request->fdm_io_trace.enabled) {
        cpu_begin = sched_getcpu();
    }
    bool probe = binding->aggregate_profile_fn && request->fdm_io_trace.enabled &&
                 getrusage(RUSAGE_THREAD, &usage_before) == 0 &&
                 clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_before) == 0;
    uint64_t host_start = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    uint64_t aggregate_start = request->fdm_io_trace.enabled ? clock_ns() : 0;
    if (binding->aggregate_profile_fn && request->fdm_io_trace.enabled) {
        FDMKV_ProfileFunction aggregate = service_step ? service_step : binding->aggregate_profile_fn;
        result = aggregate(&arguments,
            &request->fdm_io_trace.aggregate_profile, aggregate_profile_clock);
    } else if (service_step) {
        result = service_step(&arguments, NULL, NULL);
    } else {
        result = binding->aggregate_program->shared_lib.jit_fn(&arguments);
    }
    if (request->fdm_io_trace.enabled) {
        request->fdm_io_trace.aggregate_ns += clock_ns() - aggregate_start;
        request->fdm_io_trace.aggregate_host_ns += qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - host_start;
        request->fdm_io_trace.aggregate_calls++;
    }
    binding->aggregate_host_ns += qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - host_start;
    binding->aggregate_calls++;
    uint64_t host_end = probe ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    if (probe && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_after) == 0 &&
        getrusage(RUSAGE_THREAD, &usage_after) == 0) {
        FdmIoTrace *trace = &request->fdm_io_trace;
        int cpu_end = sched_getcpu();
        if (!trace->aggregate_probe_calls) {
            trace->aggregate_first_host_ns = host_start;
            trace->aggregate_cpu_begin = cpu_begin;
            trace->aggregate_tid = qemu_get_thread_id();
            const FDMKV_AppendHeader_t *header = &binding->buffer->receive->header;
            trace->aggregate_batch = header->batch;
            trace->aggregate_layer = header->layer;
            trace->aggregate_head_first = header->head_first;
            trace->aggregate_head_count = header->head_count;
        }
        trace->aggregate_last_host_ns = host_end;
        trace->aggregate_cpu_end = cpu_end;
        trace->aggregate_cpu_changes += cpu_begin >= 0 && cpu_end >= 0 && cpu_begin != cpu_end;
        trace->aggregate_probe_calls++;
        trace->aggregate_thread_cpu_ns +=
            (cpu_after.tv_sec - cpu_before.tv_sec) * INT64_C(1000000000) +
            cpu_after.tv_nsec - cpu_before.tv_nsec;
        trace->aggregate_minor_faults += usage_after.ru_minflt - usage_before.ru_minflt;
        trace->aggregate_major_faults += usage_after.ru_majflt - usage_before.ru_majflt;
        trace->aggregate_voluntary_switches += usage_after.ru_nvcsw - usage_before.ru_nvcsw;
        trace->aggregate_involuntary_switches += usage_after.ru_nivcsw - usage_before.ru_nivcsw;
    }
    if (result == FDM_KV_AGGREGATE_PROGRESS) {
        request->fdm_io_trace.retry = FDM_IO_RETRY_AGGREGATE;
        for (uint32_t index = 0; index < binding->mrs->numr; index++) {
            MemoryRange *range = &binding->mrs->mr[index];
            backend_cuda_mark_host_dirty(range->backend, range->addr, range->len);
        }
        fdm_kv_writer_wake(binding);
        request->stat.expire_time = clock_ns();
        return false;
    }
    if (result == FDM_KV_AGGREGATE_BUSY && binding->buffer->leases &&
        binding->buffer->receive->state == FDM_KV_RX_READY) {
        if (request->fdm_io_trace.enabled) {
            request->fdm_io_trace.busy_retries++;
            request->fdm_io_trace.retry = FDM_IO_RETRY_BUSY;
        }
        goto retry;
    }
    if (result == FDM_KV_AGGREGATE_NO_SPACE && fdm_kv_writer_can_progress(binding)) {
        if (request->fdm_io_trace.enabled) {
            request->fdm_io_trace.space_retries++;
            request->fdm_io_trace.retry = FDM_IO_RETRY_SPACE;
        }
        fdm_kv_writer_wake(binding);
        goto retry;
    }
release:
    if (result == FDM_KV_AGGREGATE_OK &&
        (binding->slot_tasks ? fdm_kv_slot_release(binding->buffer, slot_index) :
                               fdm_kv_receive_release(binding->buffer))) {
        request->status = NVME_SUCCESS;
        fdm_kv_writer_wake(binding);
    } else {
        request->status = result == FDM_KV_AGGREGATE_NO_SPACE ?
                          NVME_CAP_EXCEEDED | NVME_DNR : NVME_INVALID_FIELD | NVME_DNR;
    }
finish:
    if (request->status) {
        if (binding->slot_tasks) {
            fdm_kv_slot_fail(binding->buffer, slot_index);
        } else {
            fdm_kv_receive_fail(binding->buffer);
        }
    }
    binding->pending_write = NULL;
    for (uint32_t index = 0; index < binding->mrs->numr; index++) {
        MemoryRange *range = &binding->mrs->mr[index];
        backend_cuda_mark_host_dirty(range->backend, range->addr, range->len);
    }
done:
    request->fdm_kv_pending = false;
    if (request->status) {
        request->cqe.n.result = 0;
    }
    return true;
retry:
    request->stat.expire_time = clock_ns() + 10000;
    return false;
}

bool fdm_kv_complete_write(NvmeRequest *request)
{
    uint64_t start = fdm_io_trace_check_begin(request);
    MemoryNamespace *memory = request->ns->private;
    g_mutex_lock(&memory->fdm_kv_lock);
    FDMKV_Binding_t *binding = memory->fdm_kv_binding;
    uint32_t index = 0;
    bool done;
    if (binding && binding->slot_tasks) {
        for (; index < binding->buffer->input_slots; index++) {
            if (binding->slot_tasks[index].pending == request) {
                break;
            }
        }
        if (index == binding->buffer->input_slots) {
            request->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
            request->cqe.n.result = 0;
            request->fdm_kv_pending = false;
            done = true;
            goto unlock;
        }
        select_slot_locked(binding, index);
        FDMKV_InputSlot_t *slot = &binding->buffer->slots[index];
        if (!binding->buffer->failed && slot->receive->header.operation == FDM_KV_OP_DRAIN) {
            if (slot->receive->header.request_id != binding->buffer->next_aggregate_id ||
                (slot->state == FDM_KV_SLOT_RECEIVED &&
                 !fdm_kv_slot_publish(binding->buffer, index, clock_ns())) ||
                (slot->state == FDM_KV_SLOT_READY && !fdm_kv_slot_begin(binding->buffer, index))) {
                request->stat.expire_time = MAX(clock_ns() + 10000, slot->receive->max_write_ready_ns);
                done = false;
                goto unlock;
            }
        }
    }
    done = complete_write_locked(request, NULL);
    if (binding && binding->slot_tasks) {
        save_slot_locked(binding, index);
        if (binding->buffer->failed) {
            g_cond_broadcast(&binding->aggregate_wake);
        }
    }
unlock:
    g_mutex_unlock(&memory->fdm_kv_lock);
    fdm_io_trace_check_end(request, start);
    return done;
}

void fdm_kv_async_notify_locked(FDMKV_Binding_t *binding)
{
    if (binding->async_aggregate) {
        fdm_kv_attention_publish_locked(binding);
        g_cond_broadcast(&binding->aggregate_wake);
    }
}

static FDMKV_ServiceResult aggregate_step_locked(FDMKV_Binding_t *binding,
                                                 FDMKV_ProfileFunction service_step)
{
    NvmeRequest *task = binding->aggregate_request;
    if (!task->fdm_io_trace.started_ns) {
        task->fdm_io_trace.started_ns = clock_ns();
    }
    uint64_t start = fdm_io_trace_check_begin(task);
    task->fdm_io_trace.retry = FDM_IO_RETRY_NONE;
    bool done = complete_write_locked(task, service_step);
    fdm_io_trace_check_end(task, start);
    if (fdm_kv_attention_publish_locked(binding) || binding->buffer->failed) {
        g_cond_broadcast(&binding->aggregate_wake);
    }
    if (done) {
        if (task->status) {
            femu_err("FDM KV background aggregation failed: session=%" PRIu64
                     ", packet=%" PRIu64 ", status=%u\n",
                     binding->buffer->identity.session_id,
                     binding->buffer->receive->header.request_id, task->status);
        }
        task->fdm_io_trace.finished_ns = clock_ns();
        fdm_io_trace_background(task, binding->aggregate_qid);
        qatomic_set(&binding->aggregate_active, false);
    }
    return done || task->fdm_io_trace.retry == FDM_IO_RETRY_AGGREGATE ?
           FDM_KV_SERVICE_PROGRESS : FDM_KV_SERVICE_IDLE;
}

static FDMKV_ServiceResult aggregate_service_step(void *opaque,
                                                  FDMKV_ProfileFunction service_step)
{
    FDMKV_Binding_t *binding = opaque;
    if (qatomic_read(&binding->aggregate_stop)) {
        return FDM_KV_SERVICE_STOP;
    }
    if (!qatomic_read(&binding->aggregate_active)) {
        return FDM_KV_SERVICE_IDLE;
    }
    MemoryNamespace *memory = binding->fdm_ns->private;
    g_mutex_lock(&memory->fdm_kv_lock);
    FDMKV_ServiceResult result = FDM_KV_SERVICE_IDLE;
    if (binding->aggregate_stop) {
        result = FDM_KV_SERVICE_STOP;
    } else if (binding->ingress || binding->fragment_progress) {
        result = fdm_kv_consume_step_locked(binding, clock_ns());
    } else if (!binding->slot_tasks) {
        result = aggregate_step_locked(binding, service_step);
    } else {
        for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
            FDMKV_InputSlot_t *slot = &binding->buffer->slots[index];
            if (!binding->slot_tasks[index].background ||
                (!binding->buffer->failed &&
                 slot->receive->header.request_id != binding->buffer->next_aggregate_id)) {
                continue;
            }
            if (!binding->buffer->failed && slot->state == FDM_KV_SLOT_READY &&
                !fdm_kv_slot_begin(binding->buffer, index)) {
                fdm_kv_slot_fail(binding->buffer, index);
            }
            select_slot_locked(binding, index);
            result = aggregate_step_locked(binding, service_step);
            save_slot_locked(binding, index);
            break;
        }
    }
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
    NvmeRequest *task = binding->aggregate_request;
    if (binding->aggregate_service_fn) {
        FDMKV_ServiceRuntime runtime = {
            .version = CEMU_FDM_KV_SERVICE_VERSION,
            .bytes = sizeof(runtime),
            .opaque = binding,
            .step = aggregate_service_step,
            .relax = aggregate_service_relax,
        };
        int status = binding->aggregate_service_fn(&runtime);
        g_mutex_lock(&memory->fdm_kv_lock);
        if (status || !binding->aggregate_stop) {
            femu_err("FDM KV persistent service terminated unexpectedly: status=%d\n", status);
            fdm_kv_receive_fail(binding->buffer);
            backend_cuda_mark_host_dirty(binding->fdm_ns->backend, binding->buffer,
                                         binding->buffer->meta_bytes);
            fdm_kv_attention_publish_locked(binding);
        }
    } else {
        g_mutex_lock(&memory->fdm_kv_lock);
    }
    while (!binding->aggregate_service_fn && !binding->aggregate_stop) {
        if (!binding->aggregate_active) {
            g_cond_wait(&binding->aggregate_wake, &memory->fdm_kv_lock);
            continue;
        }
        if (aggregate_step_locked(binding, NULL) == FDM_KV_SERVICE_IDLE) {
            g_cond_wait(&binding->aggregate_wake, &memory->fdm_kv_lock);
        }
        g_mutex_unlock(&memory->fdm_kv_lock);
        g_thread_yield();
        g_mutex_lock(&memory->fdm_kv_lock);
    }
    if (binding->slot_tasks) {
        for (uint32_t index = 0; index < binding->buffer->input_slots; index++) {
            FDMKV_SlotTask_t *runtime = &binding->slot_tasks[index];
            if (binding->buffer->slots[index].state != FDM_KV_SLOT_EMPTY) {
                fdm_kv_slot_fail(binding->buffer, index);
            }
            if (runtime->background) {
                runtime->task.status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
                runtime->task.fdm_io_trace.finished_ns = clock_ns();
                fdm_io_trace_background(&runtime->task, runtime->qid);
                runtime->pending = NULL;
                runtime->background = false;
            }
        }
        binding->pending_write = NULL;
        qatomic_set(&binding->aggregate_active, false);
    } else if (binding->aggregate_active) {
        fdm_kv_receive_fail(binding->buffer);
        binding->pending_write = NULL;
        task->status = NVME_INTERNAL_DEV_ERROR | NVME_DNR;
        task->fdm_io_trace.finished_ns = clock_ns();
        fdm_io_trace_background(task, binding->aggregate_qid);
        qatomic_set(&binding->aggregate_active, false);
    }
    g_cond_broadcast(&binding->aggregate_wake);
    g_mutex_unlock(&memory->fdm_kv_lock);
    return NULL;
}

bool fdm_kv_input_busy(FemuCtrl *ctrl, const NvmeCmd *command)
{
    uint32_t nsid = le32_to_cpu(command->nsid);
    if (command->opcode != NVME_CMD_MEMORY_WRITE || !nsid || nsid > ctrl->num_namespaces) {
        return false;
    }
    NvmeNamespace *ns = nvme_find_namespace(ctrl, nsid);
    if (ns->csi != NVME_CSI_MEMORY) {
        return false;
    }
    MemoryNamespace *memory = ns->private;
    g_rw_lock_reader_lock(&memory->fdm_kv_binding_lock);
    FDMKV_Binding_t *binding = memory->fdm_kv_binding;
    if (binding && (binding->ingress || binding->fragment_progress)) {
        /* 新协议在有界准入区接管，不能沿用旧路径在 SQ 头等 input 空槽。 */
        g_rw_lock_reader_unlock(&memory->fdm_kv_binding_lock);
        return false;
    }
    const NvmeMemoryWriteCmd *write = (const void *)command;
    uint64_t offset = le64_to_cpu(write->sb);
    bool busy = binding && qatomic_read(&binding->aggregate_active) &&
        offset >= binding->input_sb && offset - binding->input_sb < binding->input_bytes;
    if (binding && binding->slot_tasks && offset >= binding->input_sb &&
        offset - binding->input_sb < binding->input_bytes) {
        uint64_t transfer = le32_to_cpu(write->rsvd13[0]) |
                            ((uint64_t)le32_to_cpu(write->rsvd13[1]) << 32);
        uint64_t total = le32_to_cpu(write->rsvd13[2]);
        uint64_t length = le32_to_cpu(write->wl);
        g_mutex_lock(&memory->fdm_kv_lock);
        busy = !binding->buffer->failed && !binding->aggregate_stop &&
            !binding->buffer->draining && !binding->buffer->sealed &&
            transfer > binding->buffer->last_transfer_id && total && !(total % 512) &&
            total <= binding->input_bytes && length && !(length % 4) &&
            offset >= binding->input_sb && !((offset - binding->input_sb) % 4) &&
            offset - binding->input_sb < total && length <= total - (offset - binding->input_sb);
        for (uint32_t index = 0; busy && index < binding->buffer->input_slots; index++) {
            const FDMKV_InputSlot_t *slot = &binding->buffer->slots[index];
            if (slot->state == FDM_KV_SLOT_EMPTY || slot->state == FDM_KV_SLOT_RECEIVING ||
                slot->state == FDM_KV_SLOT_RECEIVED ||
                slot->receive->header.operation == FDM_KV_OP_DRAIN) {
                busy = false;
            }
        }
        g_mutex_unlock(&memory->fdm_kv_lock);
    }
    g_rw_lock_reader_unlock(&memory->fdm_kv_binding_lock);
    return busy;
}

void fdm_kv_aggregators_stop(FemuCtrl *ctrl)
{
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
        MemoryNamespace *memory = binding->fdm_ns->private;
        g_mutex_lock(&memory->fdm_kv_lock);
        qatomic_set(&binding->aggregate_stop, true);
        g_cond_broadcast(&binding->aggregate_wake);
        g_mutex_unlock(&memory->fdm_kv_lock);
    }
    for (GList *entry = ctrl->fdm_kv_bindings; entry; entry = entry->next) {
        FDMKV_Binding_t *binding = entry->data;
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

uint16_t fdm_kv_write_check(const FDMKV_Binding_t *binding,
                            uint64_t offset, uint64_t bytes, bool *input)
{
    *input = false;
    if (!bytes && fdm_kv_range_overlaps(binding, offset, 1)) {
        return NVME_INVALID_FIELD | NVME_DNR;
    }
    if (!fdm_kv_range_overlaps(binding, offset, bytes)) {
        return NVME_SUCCESS;
    }
    if (offset < binding->input_sb || offset - binding->input_sb >= binding->input_bytes ||
        bytes > binding->input_bytes - (offset - binding->input_sb)) {
        return NVME_INVALID_FIELD | NVME_DNR;
    }
    if (binding->slot_tasks) {
        if (binding->aggregate_stop) {
            return NVME_CMD_SEQ_ERROR | NVME_DNR;
        }
        *input = true;
        return NVME_SUCCESS;
    }
    FDMKV_ReceiveResult result = fdm_kv_receive_check(
        binding->buffer, offset - binding->input_sb, bytes);
    if (result == FDM_KV_RECEIVE_BUSY) {
        return NVME_CMD_SEQ_ERROR | NVME_DNR;
    }
    if (result != FDM_KV_RECEIVE_ACCEPTED) {
        return NVME_INVALID_FIELD | NVME_DNR;
    }
    *input = true;
    return NVME_SUCCESS;
}

void fdm_kv_bindings_clear(FemuCtrl *ctrl)
{
    while (ctrl->fdm_kv_bindings) {
        FDMKV_Binding_t *binding = ctrl->fdm_kv_bindings->data;
        bool released = unbind_buffer(binding->mrs, true);
        assert(released);
    }
}
