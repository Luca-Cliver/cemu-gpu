#ifndef CEMU_FDM_KV_AGGREGATE_H
#define CEMU_FDM_KV_AGGREGATE_H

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

#define CEMU_FDM_KV_SERVICE_VERSION 2U

typedef enum FDMKV_ServiceResult {
    FDM_KV_SERVICE_STOP,
    FDM_KV_SERVICE_IDLE,
    FDM_KV_SERVICE_PROGRESS,
} FDMKV_ServiceResult;

typedef struct FDMKV_ServiceRuntime {
    uint32_t version;
    uint32_t bytes;
    void *opaque;
    FDMKV_ServiceResult (*step)(void *opaque);
    void (*relax)(void *opaque, FDMKV_ServiceResult result);
} FDMKV_ServiceRuntime;

typedef int (*FDMKV_ServiceFunction)(const FDMKV_ServiceRuntime *runtime);
int fdm_kv_aggregate_service_v2(const FDMKV_ServiceRuntime *runtime);

#endif
