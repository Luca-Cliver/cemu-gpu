#ifndef CEMU_FDM_KV_AGGREGATE_H
#define CEMU_FDM_KV_AGGREGATE_H

#include <stdbool.h>
#include "fdm_kv_buffer_abi.h"

#define CEMU_FDM_KV_AGGREGATE_COMMAND UINT64_C(0x46444d4b56414731)

typedef enum FDMKV_AggregateResult {
    FDM_KV_AGGREGATE_OK,
    FDM_KV_AGGREGATE_INVALID,
    FDM_KV_AGGREGATE_BUSY,
    FDM_KV_AGGREGATE_NO_SPACE,
    FDM_KV_AGGREGATE_WAIT_TIME,
    FDM_KV_AGGREGATE_PROGRESS,
} FDMKV_AggregateResult;

struct cemu_args;
long long fdm_kv_aggregate(struct cemu_args *args);

#define CEMU_FDM_KV_SERVICE_VERSION 3U

typedef enum FDMKV_ServiceResult {
    FDM_KV_SERVICE_STOP,
    FDM_KV_SERVICE_IDLE,
    FDM_KV_SERVICE_PROGRESS,
    FDM_KV_SERVICE_SKIP,
    FDM_KV_SERVICE_MORE,
} FDMKV_ServiceResult;

typedef struct FDMKV_ServiceRuntime {
    uint32_t version;
    uint32_t bytes;
    void *opaque;
    FDMKV_ServiceResult (*poll)(void *opaque);
    void (*relax)(void *opaque, FDMKV_ServiceResult result);
} FDMKV_ServiceRuntime;

typedef int (*FDMKV_ServiceFunction)(const FDMKV_ServiceRuntime *runtime);
int fdm_kv_aggregate_service_v3(const FDMKV_ServiceRuntime *runtime);

typedef struct FDMKV_InputWindow {
    const FDMKV_InputSlot_t *slots;
    uint32_t count;
    void *opaque;
    FDMKV_ServiceResult (*try_consume)(void *opaque, uint32_t slot);
} FDMKV_InputWindow;

typedef struct FDMKV_BackgroundRuntime {
    void *opaque;
    void (*set_lock)(void *opaque, bool acquire);
    void (*publish)(void *opaque, const uint32_t *pages, uint32_t count, bool wake_writer);
} FDMKV_BackgroundRuntime;

struct FDMKV_FragmentProgress;

typedef struct FDMKV_Operator {
    void *state;
    FDMKV_ServiceFunction run;
    void (*dispatch)(void *state, const FDMKV_InputWindow *inputs);
    long long (*consume)(void *state, void *args);
    bool (*background_pending)(const void *state);
    bool (*background_step)(void *state, const FDMKV_BackgroundRuntime *runtime);
    bool (*flush)(void *state);
    void (*destroy)(void *state);
    bool token_fallback;
} FDMKV_Operator;

typedef bool (*FDMKV_OperatorInit)(uint32_t version, uint32_t bytes, FDMKV_Operator *ops,
    FDMKV_Buffer_t *buffer, struct FDMKV_FragmentProgress *progress);

#endif
