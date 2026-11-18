#ifndef CEMU_FDM_KV_BINDING_H
#define CEMU_FDM_KV_BINDING_H

#include "nvme.h"
#include "csd/compute.h"
#include "fdm_kv_buffer.h"
#include "fdm_kv_ingress.h"
#include "fdm_kv_receive.h"

typedef struct FDMKV_Writer FDMKV_Writer_t;

typedef struct FDMKV_SlotTask {
    NvmeRequest *pending;
    NvmeRequest task;
    uint16_t qid;
    bool background;
} FDMKV_SlotTask_t;

typedef struct FDMKV_Binding {
    NvmeNamespace *nvm_ns;
    NvmeNamespace *fdm_ns;
    MemoryRangeSet *mrs;
    FDMKV_Buffer_t *buffer;
    Program *aggregate_program;
    FDMKV_ProfileFunction aggregate_profile_fn;
    FDMKV_ServiceFunction aggregate_service_fn;
    FDMKV_Writer_t *writer;
    NvmeRequest *pending_write;
    NvmeRequest *aggregate_request;
    FDMKV_SlotTask_t *slot_tasks;
    /* 新描述协议的接收上下文；旧同步绑定保持 NULL，不混用两套槽状态。 */
    FDMKV_Ingress *ingress;
    FDMKV_Reorder *reorder;
    FDMKV_FragmentProgress *fragment_progress;
    /* 算子独占 CONSUMING 槽和暂存区期间，接收端可独立推进其他槽。 */
    GMutex fragment_rx_lock;
    bool fragment_rx_parallel;
    FDMKV_FragmentFunction aggregate_fragment_fn;
    uint32_t fragment_completion_policy;
    NvmeRequest *fragment_drain_request;
    FDMKV_ReorderFunction aggregate_reorder_fn;
    FDMKV_RescueFunction rescue_reserve_fn;
    uint32_t consume_cursor;
    uint64_t ingress_highest_transfer;
    uint64_t drain_transfer;
    QTAILQ_HEAD(, NvmeRequest) ingress_requests;
    uint32_t ingress_request_count;
    uint32_t ingress_command_capacity;
    GThread *aggregate_worker;
    GCond aggregate_wake;
    GList *waiting_attention;
    bool async_aggregate;
    bool aggregate_active;
    bool aggregate_stop;
    uint16_t aggregate_qid;
    uint64_t input_sb;
    uint64_t input_bytes;
    uint64_t aggregate_calls;
    uint64_t aggregate_host_ns;
} FDMKV_Binding_t;

uint16_t fdm_kv_bind(NvmeNamespace *compute_ns, MemoryRangeSet *mrs,
                     const FDMKV_BindSlotsParams_t *wire, uint32_t bytes, Program *program);
bool fdm_kv_unbind(MemoryRangeSet *mrs);
bool fdm_kv_queue_capacity_available(FemuCtrl *ctrl, uint32_t additional);
void fdm_kv_bindings_clear(FemuCtrl *ctrl);
bool fdm_kv_complete_write(NvmeRequest *request);
bool fdm_kv_input_busy(FemuCtrl *ctrl, const NvmeCmd *command);
void fdm_kv_async_notify_locked(FDMKV_Binding_t *binding);
void fdm_kv_aggregators_stop(FemuCtrl *ctrl);
bool fdm_kv_range_overlaps(const FDMKV_Binding_t *binding,
                           uint64_t offset, uint64_t bytes);
uint16_t fdm_kv_write_check(const FDMKV_Binding_t *binding,
                            uint64_t offset, uint64_t bytes, bool *input);

/* 调用者持有 binding 生命周期保护和 fdm_kv_lock；目前仅供新路径接入。 */
bool fdm_kv_ingress_prepare_locked(FDMKV_Binding_t *binding,
    uint32_t packets, uint32_t commands, uint32_t identity_window, size_t memory_budget);
FDMKV_AdmissionResult fdm_kv_ingress_submit_locked(FDMKV_Binding_t *binding,
                                                  NvmeRequest *request);
FDMKV_IngressStep fdm_kv_ingress_step_locked(FDMKV_Binding_t *binding,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *granted);
FDMKV_ReceiveResult fdm_kv_ingress_receive_locked(FDMKV_Binding_t *binding,
    uint64_t transfer_id, FDMKV_AdmissionCommand *completed);

typedef enum FDMKV_RequestClaim {
    FDM_KV_REQUEST_LEGACY,
    FDM_KV_REQUEST_OWNED,
    FDM_KV_REQUEST_REJECTED,
} FDMKV_RequestClaim;
typedef void (*FDMKV_RequestFinish)(FemuCtrl *ctrl, NvmeRequest *request);
FDMKV_RequestClaim fdm_kv_request_claim(NvmeRequest *request);
bool fdm_kv_request_abort(FemuCtrl *ctrl, uint16_t sqid, uint16_t cid);
void fdm_kv_requests_poll(FemuCtrl *ctrl, FDMKV_RequestFinish finish);
void fdm_kv_requests_step_locked(FDMKV_Binding_t *binding, uint32_t budget,
    uint64_t now_ns, FDMKV_RequestFinish finish);
/* 仅在 poller、聚合及写回消费者均已停止后调用；reset 不再向旧 CQ 写完成。 */
void fdm_kv_requests_reset(FemuCtrl *ctrl);
void fdm_kv_requests_cancel_locked(FDMKV_Binding_t *binding,
    FDMKV_RequestFinish finish);
bool fdm_kv_fragment_submit_locked(FDMKV_Binding_t *binding, NvmeRequest *request);
void fdm_kv_fragment_requests_step_locked(FDMKV_Binding_t *binding, uint32_t budget,
    uint64_t now_ns, FDMKV_RequestFinish finish);
/* 常驻服务每次最多执行一个 chunk；调用者持有 KV 元数据锁。 */
FDMKV_ServiceResult fdm_kv_consume_step_locked(FDMKV_Binding_t *binding,
                                              uint64_t now_ns);
bool fdm_kv_rescue_eligible_locked(void *opaque,
                                  const FDMKV_AdmissionDescriptor_t *descriptor);

#endif
