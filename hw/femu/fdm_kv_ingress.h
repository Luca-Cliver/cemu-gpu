#ifndef CEMU_FDM_KV_INGRESS_H
#define CEMU_FDM_KV_INGRESS_H

#include "fdm_kv_admission.h"

typedef struct FDMKV_Ingress FDMKV_Ingress;

typedef enum FDMKV_IngressStep {
    FDM_KV_INGRESS_IDLE,
    FDM_KV_INGRESS_SLOT,
    FDM_KV_INGRESS_DESCRIPTOR,
    FDM_KV_INGRESS_FAILED,
} FDMKV_IngressStep;

/* 回调同步读取控制描述，不读取包内 KV；返回 true 表示完整读取成功。 */
typedef bool (*FDMKV_DescriptorRead)(void *opaque, uint64_t address,
                                    void *destination, size_t bytes);

FDMKV_Ingress *fdm_kv_ingress_create(const FDMKV_AdmissionConfig *config,
                                    uint32_t namespace_id, uint64_t input_sb);
bool fdm_kv_ingress_destroy(FDMKV_Ingress *ingress);
FDMKV_Admission *fdm_kv_ingress_admission(FDMKV_Ingress *ingress);
FDMKV_AdmissionResult fdm_kv_ingress_submit(FDMKV_Ingress *ingress,
    const void *command, size_t bytes, void *request);
FDMKV_IngressStep fdm_kv_ingress_step(FDMKV_Ingress *ingress,
    FDMKV_DescriptorRead read, void *read_opaque,
    FDMKV_RescueEligible eligible, void *eligible_opaque,
    FDMKV_AdmissionInfo *granted);

#endif
