#include "fdm_kv_ingress.h"
#include "fdm_kv_protocol.h"
#include <stdlib.h>

struct FDMKV_Ingress {
    FDMKV_Admission *admission;
    FDMKV_Identity_t identity;
    uint32_t namespace_id;
    uint64_t input_sb;
};

FDMKV_Ingress *fdm_kv_ingress_create(const FDMKV_AdmissionConfig *config,
                                    uint32_t namespace_id, uint64_t input_sb)
{
    if (!config || !namespace_id || input_sb % 512 ||
        input_sb > UINT64_MAX - config->max_packet_bytes ||
        config->memory_budget < sizeof(FDMKV_Ingress)) {
        return NULL;
    }
    FDMKV_Ingress *ingress = calloc(1, sizeof(*ingress));
    if (!ingress) {
        return NULL;
    }
    FDMKV_AdmissionConfig budgeted = *config;
    budgeted.memory_budget -= sizeof(*ingress);
    ingress->admission = fdm_kv_admission_create(&budgeted);
    if (!ingress->admission) {
        free(ingress);
        return NULL;
    }
    ingress->identity = config->identity;
    ingress->namespace_id = namespace_id;
    ingress->input_sb = input_sb;
    return ingress;
}

bool fdm_kv_ingress_destroy(FDMKV_Ingress *ingress)
{
    if (!ingress) {
        return true;
    }
    /* 有命令、描述读取或消费者引用时，不允许随 binding 一起释放。 */
    if (!fdm_kv_admission_destroy(ingress->admission)) {
        return false;
    }
    free(ingress);
    return true;
}

FDMKV_Admission *fdm_kv_ingress_admission(FDMKV_Ingress *ingress)
{
    return ingress ? ingress->admission : NULL;
}

FDMKV_AdmissionResult fdm_kv_ingress_submit(FDMKV_Ingress *ingress,
    const void *command, size_t bytes, void *request)
{
    if (!ingress || !command || bytes != 64) {
        return FDM_KV_ADMIT_INVALID;
    }
    const uint8_t *wire = command;
    /* 新协议只接受普通 PRP memory-write；MPTR 不借作坐标描述地址。 */
    if (wire[0] != 0x05 || wire[1] ||
        fdm_kv_wire_u32(wire, 4) != ingress->namespace_id ||
        fdm_kv_wire_u64(wire, 16) || !fdm_kv_wire_u64(wire, 24)) {
        return FDM_KV_ADMIT_INVALID;
    }
    uint64_t start = fdm_kv_wire_u64(wire, 40);
    if (start < ingress->input_sb) {
        return FDM_KV_ADMIT_INVALID;
    }
    /* CDW2/3 是描述地址，CDW13/14 是包号，CDW15 是整包长度。 */
    return fdm_kv_admission_push(ingress->admission, &ingress->identity,
        fdm_kv_wire_u64(wire, 52), fdm_kv_wire_u64(wire, 8),
        fdm_kv_wire_u32(wire, 60), start - ingress->input_sb,
        fdm_kv_wire_u32(wire, 48), request);
}

FDMKV_IngressStep fdm_kv_ingress_step(FDMKV_Ingress *ingress,
    FDMKV_DescriptorRead read, void *read_opaque,
    FDMKV_RescueEligible eligible, void *eligible_opaque,
    FDMKV_AdmissionInfo *granted)
{
    if (!ingress || !granted || fdm_kv_admission_stats(ingress->admission).failed) {
        return FDM_KV_INGRESS_FAILED;
    }
    FDMKV_AdmissionInfo info;
    /* 先利用空闲普通槽或缓存的补洞坐标，避免无谓的描述 DMA。 */
    if (fdm_kv_admission_schedule(ingress->admission, eligible, eligible_opaque, &info)) {
        *granted = info;
        return FDM_KV_INGRESS_SLOT;
    }
    if (!read || !fdm_kv_admission_descriptor_begin(ingress->admission, &info)) {
        return FDM_KV_INGRESS_IDLE;
    }
    uint8_t descriptor[CEMU_FDM_KV_ADMISSION_BYTES];
    bool success = read(read_opaque, info.descriptor_address, descriptor, sizeof(descriptor));
    /* 即使读取失败也必须结束 reading 引用；不能解析未完整读取的栈缓冲区。 */
    if (!fdm_kv_admission_descriptor_end(ingress->admission, info.transfer_id,
                                        success ? descriptor : NULL,
                                        success ? sizeof(descriptor) : 0)) {
        return FDM_KV_INGRESS_FAILED;
    }
    if (fdm_kv_admission_schedule(ingress->admission, eligible, eligible_opaque, &info)) {
        *granted = info;
        return FDM_KV_INGRESS_SLOT;
    }
    /* 每次至多读取一个描述，避免一个 binding 长时间占据设备调度线程。 */
    return FDM_KV_INGRESS_DESCRIPTOR;
}
