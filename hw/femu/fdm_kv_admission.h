#ifndef CEMU_FDM_KV_ADMISSION_H
#define CEMU_FDM_KV_ADMISSION_H

#include <stdbool.h>
#include <stddef.h>
#include "fdm_kv_buffer_abi.h"

typedef struct FDMKV_Admission FDMKV_Admission;

typedef enum FDMKV_AdmissionResult {
    FDM_KV_ADMIT_OK,
    FDM_KV_ADMIT_WAIT,
    FDM_KV_ADMIT_CAPACITY,
    FDM_KV_ADMIT_INVALID,
    FDM_KV_ADMIT_FAILED,
    FDM_KV_ADMIT_ID_WINDOW,
} FDMKV_AdmissionResult;

typedef struct FDMKV_AdmissionConfig {
    FDMKV_Identity_t identity;
    FDMKV_Geometry_t geometry;
    uint32_t packets;
    uint32_t commands;
    uint32_t normal_slots;
    uint32_t identity_window;
    uint32_t max_packet_bytes;
    size_t memory_budget;
} FDMKV_AdmissionConfig;

typedef struct FDMKV_AdmissionCommand {
    uint64_t handle;
    uint64_t transfer_id;
    uint64_t offset;
    uint32_t bytes;
    uint32_t slot;
    void *request;
    bool cancelled;
} FDMKV_AdmissionCommand;

typedef struct FDMKV_AdmissionInfo {
    uint64_t transfer_id;
    uint64_t descriptor_address;
    uint32_t wire_bytes;
    uint32_t slot;
    uint32_t commands;
    uint32_t leases;
    bool descriptor_reading;
    bool descriptor_valid;
    bool closed;
} FDMKV_AdmissionInfo;

typedef struct FDMKV_AdmissionStats {
    size_t memory_bytes;
    uint32_t packets;
    uint32_t commands;
    uint32_t waiting_packets;
    uint32_t peak_packets;
    uint32_t peak_commands;
    uint32_t peak_waiting_packets;
    uint64_t descriptor_reads;
    uint64_t retired_prefix;
    bool failed;
} FDMKV_AdmissionStats;

typedef bool (*FDMKV_RescueEligible)(void *opaque,
                                   const FDMKV_AdmissionDescriptor_t *descriptor);

FDMKV_Admission *fdm_kv_admission_create(const FDMKV_AdmissionConfig *config);
bool fdm_kv_admission_destroy(FDMKV_Admission *admission);
FDMKV_AdmissionResult fdm_kv_admission_push(FDMKV_Admission *admission,
    const FDMKV_Identity_t *identity, uint64_t transfer_id,
    uint64_t descriptor_address, uint32_t wire_bytes,
    uint64_t offset, uint32_t bytes, void *request);
bool fdm_kv_admission_info(const FDMKV_Admission *admission,
                           uint64_t transfer_id, FDMKV_AdmissionInfo *info);
bool fdm_kv_admission_next(const FDMKV_Admission *admission,
                           uint32_t *cursor, FDMKV_AdmissionInfo *info);
FDMKV_AdmissionStats fdm_kv_admission_stats(const FDMKV_Admission *admission);
bool fdm_kv_admission_schedule(FDMKV_Admission *admission,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *info);
bool fdm_kv_admission_descriptor_begin(FDMKV_Admission *admission,
                                      FDMKV_AdmissionInfo *info);
bool fdm_kv_admission_descriptor_end(FDMKV_Admission *admission,
    uint64_t transfer_id, const void *wire, size_t bytes);
bool fdm_kv_admission_match_header(FDMKV_Admission *admission,
    uint64_t transfer_id, const FDMKV_AppendHeader_t *header);
bool fdm_kv_admission_pop(FDMKV_Admission *admission,
                         uint64_t transfer_id, FDMKV_AdmissionCommand *command);
bool fdm_kv_admission_complete(FDMKV_Admission *admission, uint64_t handle);
bool fdm_kv_admission_close(FDMKV_Admission *admission, uint64_t transfer_id);
bool fdm_kv_admission_pin(FDMKV_Admission *admission, uint64_t transfer_id);
bool fdm_kv_admission_unpin(FDMKV_Admission *admission, uint64_t transfer_id);
bool fdm_kv_admission_retire(FDMKV_Admission *admission, uint64_t transfer_id);
void fdm_kv_admission_fail(FDMKV_Admission *admission);

#endif
