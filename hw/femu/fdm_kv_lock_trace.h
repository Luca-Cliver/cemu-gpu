#ifndef CEMU_FDM_KV_LOCK_TRACE_H
#define CEMU_FDM_KV_LOCK_TRACE_H

#include "qemu/seqlock.h"
#include "qemu/timer.h"

typedef enum {
    FDM_LOCK_OTHER, FDM_LOCK_AGGREGATE, FDM_LOCK_WRITEBACK, FDM_LOCK_STATES
} FdmKvLockOwner;

typedef struct {
    bool enabled;
    QemuSeqLock sequence;
    FdmKvLockOwner owner;
    uint64_t since, total[FDM_LOCK_STATES];
} FdmKvLockTrace;

typedef struct {
    uint64_t now, aggregate, writeback;
} FdmKvLockSnapshot;

/* 状态只在持有 KV 元数据锁时切换；OTHER 也包括未持锁和调度空隙。 */
static inline void fdm_kv_lock_owner(FdmKvLockTrace *trace, FdmKvLockOwner next)
{
    if (!trace->enabled || trace->owner == next) return;
    seqlock_write_begin(&trace->sequence);
    uint64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
    if (trace->owner != FDM_LOCK_OTHER) {
        uint64_t *total = &trace->total[trace->owner];
        qatomic_set(total, *total + now - trace->since);
    }
    qatomic_set(&trace->since, now);
    qatomic_set(&trace->owner, next);
    seqlock_write_end(&trace->sequence);
}

/* 首尾累计值之差就是与等待窗口的交集，不把首次遇到的 owner 算满全程。 */
static inline FdmKvLockSnapshot fdm_kv_lock_snapshot(FdmKvLockTrace *trace)
{
    FdmKvLockSnapshot result;
    unsigned sequence;
    do {
        sequence = seqlock_read_begin(&trace->sequence);
        result.aggregate = qatomic_read(&trace->total[FDM_LOCK_AGGREGATE]);
        result.writeback = qatomic_read(&trace->total[FDM_LOCK_WRITEBACK]);
        FdmKvLockOwner owner = qatomic_read(&trace->owner);
        uint64_t since = qatomic_read(&trace->since);
        result.now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
        if (owner == FDM_LOCK_AGGREGATE) result.aggregate += result.now - since;
        if (owner == FDM_LOCK_WRITEBACK) result.writeback += result.now - since;
    } while (seqlock_read_retry(&trace->sequence, sequence));
    return result;
}

#endif
