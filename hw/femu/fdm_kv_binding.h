#ifndef CEMU_FDM_KV_BINDING_H
#define CEMU_FDM_KV_BINDING_H

#include "nvme.h"
#include "csd/compute.h"
#include "fdm_kv_buffer.h"
#include "fdm_kv_receive.h"
#include "fdm_kv_lock_trace.h"

typedef struct FDMKV_Writer FDMKV_Writer_t;

/* 同步尾片只留快照；异步命令在该片消费前一直由 ingress 队列持有。 */
typedef struct FDMKV_BankEntry {
    NvmeRequest *pending;
    uint32_t offset, bytes;
    uint64_t ready_ns, accepted_ns, command_id, token_first;
    uint16_t qid;
    bool trace_enabled;
    NvmeCmd cmd;
} FDMKV_BankEntry;

typedef struct FDMKV_SlotTask {
    GMutex payload_lock;
    NvmeRequest *pending;
    NvmeRequest task;
    uint16_t qid;
    bool background;
    FDMKV_BankEntry *entries;
    uint32_t entry_count, entry_next, used_bytes, grant_offset;
    bool sealed, appending;
} FDMKV_SlotTask_t;

typedef struct FDMKV_Binding {
    NvmeNamespace *nvm_ns;
    NvmeNamespace *fdm_ns;
    MemoryRangeSet *mrs;
    FDMKV_Buffer_t *buffer;
    Program *aggregate_program;
    FDMKV_ServiceFunction aggregate_service_fn;
    FDMKV_Writer_t *writer;
    FDMKV_SlotTask_t *slot_tasks;
    FDMKV_FragmentProgress *fragment_progress;
    /* 队列、槽位交接及 pending 指针；不在此锁下做 DMA 或调用聚合算子。 */
    GMutex fragment_rx_lock;
    FDMKV_FragmentFunction aggregate_fragment_fn;
    uint32_t fragment_completion_policy;
    NvmeRequest *fragment_drain_request;
    uint64_t drain_next_report_ns;
    uint32_t consume_cursor;
    uint32_t bank_entries;
    uint64_t trace_command_sequence;
    QTAILQ_HEAD(, NvmeRequest) ingress_requests;
    uint32_t ingress_request_count;
    uint32_t ingress_command_capacity;
    GThread *aggregate_worker;
    GThread *channel_worker;
    FDMKV_ChannelQueue channel_queue;
    FDMKV_DeferredFragment deferred_fragment_fn;
    FDMKV_TransposePage transpose_page_fn;
    GCond channel_wake;
    bool channel_tails_queued;
    uint64_t transposed_pages, channel_fallback_bytes;
    GCond aggregate_wake;
    GList *waiting_attention;
    uint32_t attention_jobs; /* 已派发的 EXEC 引用，包括尚在等 Q 的 worker。 */
    FdmKvLockTrace lock_trace;
    bool aggregate_stop;
    bool failure_notified;
    uint64_t input_sb;
    uint64_t input_bytes;
    uint64_t aggregate_calls;
    uint64_t aggregate_host_ns;
} FDMKV_Binding_t;

uint16_t fdm_kv_bind(NvmeNamespace *compute_ns, MemoryRangeSet *mrs,
                     const FDMKV_BindFragmentParams_t *wire, uint32_t bytes, Program *program);
bool fdm_kv_unbind(MemoryRangeSet *mrs);
bool fdm_kv_queue_capacity_available(FemuCtrl *ctrl, uint32_t additional);
void fdm_kv_bindings_clear(FemuCtrl *ctrl);
void fdm_kv_async_notify_locked(FDMKV_Binding_t *binding);
void fdm_kv_aggregators_stop(FemuCtrl *ctrl);
bool fdm_kv_range_overlaps(const FDMKV_Binding_t *binding,
                           uint64_t offset, uint64_t bytes);

typedef enum FDMKV_RequestClaim {
    FDM_KV_REQUEST_UNCLAIMED,
    FDM_KV_REQUEST_OWNED,
    FDM_KV_REQUEST_REJECTED,
} FDMKV_RequestClaim;
typedef void (*FDMKV_RequestFinish)(FemuCtrl *ctrl, NvmeRequest *request);
FDMKV_RequestClaim fdm_kv_request_claim(NvmeRequest *request);
bool fdm_kv_request_abort(FemuCtrl *ctrl, uint16_t sqid, uint16_t cid);
void fdm_kv_requests_poll(FemuCtrl *ctrl, FDMKV_RequestFinish finish);
void fdm_kv_flush_ingress_log(void);
/* 仅在 poller、聚合及写回消费者均已停止后调用；reset 不再向旧 CQ 写完成。 */
void fdm_kv_requests_reset(FemuCtrl *ctrl);
void fdm_kv_requests_cancel_locked(FDMKV_Binding_t *binding,
    FDMKV_RequestFinish finish);
bool fdm_kv_fragment_submit_locked(FDMKV_Binding_t *binding, NvmeRequest *request);
void fdm_kv_bank_advance_locked(FDMKV_Binding_t *binding, uint32_t index);
void fdm_kv_fragment_requests_step_locked(FDMKV_Binding_t *binding, uint32_t budget,
    uint64_t now_ns, FDMKV_RequestFinish finish);
/* 常驻服务每次最多执行一个 chunk；调用者持有 KV 元数据锁。 */
FDMKV_ServiceResult fdm_kv_consume_step_locked(FDMKV_Binding_t *binding,
                                              uint64_t now_ns);

#endif
