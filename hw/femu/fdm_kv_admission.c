#include "fdm_kv_admission.h"
#include "fdm_kv_protocol.h"
#include <stdlib.h>
#include <string.h>

#define NO_INDEX UINT32_MAX

typedef struct AdmissionPacket {
    FDMKV_AdmissionInfo info;
    FDMKV_AdmissionDescriptor_t descriptor;
    uint32_t hash_next;
    uint32_t wait_prev;
    uint32_t wait_next;
    uint32_t command_head;
    uint32_t command_tail;
} AdmissionPacket;

typedef struct AdmissionCommand {
    FDMKV_AdmissionCommand command;
    uint32_t packet;
    uint32_t next;
    bool active;
} AdmissionCommand;

struct FDMKV_Admission {
    FDMKV_AdmissionConfig config;
    FDMKV_AdmissionStats stats;
    AdmissionPacket *packets;
    AdmissionCommand *commands;
    uint32_t *buckets;
    uint32_t *slots;
    uint8_t *retired;
    uint32_t packet_free;
    uint32_t command_free;
    uint32_t wait_head;
    uint32_t wait_tail;
    uint32_t command_generation;
};

static uint32_t bucket_for(const FDMKV_Admission *admission, uint64_t transfer_id)
{
    transfer_id ^= transfer_id >> 33;
    transfer_id *= UINT64_C(0xff51afd7ed558ccd);
    transfer_id ^= transfer_id >> 33;
    return transfer_id % admission->config.packets;
}

static uint32_t find_packet(const FDMKV_Admission *admission, uint64_t transfer_id)
{
    /* 只扫描对应哈希桶的包链，不扫描全部待准入 NVMe 命令。 */
    if (!admission || !transfer_id) {
        return NO_INDEX;
    }
    uint32_t index = admission->buckets[bucket_for(admission, transfer_id)];
    while (index != NO_INDEX) {
        if (admission->packets[index].info.transfer_id == transfer_id) {
            return index;
        }
        index = admission->packets[index].hash_next;
    }
    return NO_INDEX;
}

static bool add_budget(size_t *total, size_t count, size_t bytes)
{
    if (count > (SIZE_MAX - *total) / bytes) {
        return false;
    }
    *total += count * bytes;
    return true;
}

FDMKV_Admission *fdm_kv_admission_create(const FDMKV_AdmissionConfig *config)
{
    size_t memory = sizeof(FDMKV_Admission);
    if (!config || !config->packets || config->packets == NO_INDEX ||
        config->commands < config->packets || config->commands == NO_INDEX ||
        !config->normal_slots || config->normal_slots >= config->packets ||
        config->identity_window < config->packets ||
        config->max_packet_bytes < 512 || config->max_packet_bytes % 512 ||
        !config->geometry.batches || !config->geometry.layers ||
        !config->geometry.heads || !config->geometry.head_dim ||
        !config->geometry.element_bytes || !config->geometry.max_tokens ||
        !add_budget(&memory, config->packets, sizeof(AdmissionPacket)) ||
        !add_budget(&memory, config->commands, sizeof(AdmissionCommand)) ||
        !add_budget(&memory, config->packets, sizeof(uint32_t)) ||
        !add_budget(&memory, (size_t)config->normal_slots + 1, sizeof(uint32_t)) ||
        !add_budget(&memory, config->identity_window / 8 +
                     (config->identity_window % 8 != 0), 1) ||
        memory > config->memory_budget) {
        return NULL;
    }
    FDMKV_Admission *admission = calloc(1, sizeof(*admission));
    if (!admission) {
        return NULL;
    }
    admission->config = *config;
    admission->packets = calloc(config->packets, sizeof(*admission->packets));
    admission->commands = calloc(config->commands, sizeof(*admission->commands));
    admission->buckets = malloc((size_t)config->packets * sizeof(uint32_t));
    admission->slots = malloc(((size_t)config->normal_slots + 1) * sizeof(uint32_t));
    admission->retired = calloc(config->identity_window / 8 +
                                (config->identity_window % 8 != 0), 1);
    if (!admission->packets || !admission->commands || !admission->buckets ||
        !admission->slots || !admission->retired) {
        fdm_kv_admission_destroy(admission);
        return NULL;
    }
    for (uint32_t index = 0; index < config->packets; index++) {
        admission->buckets[index] = NO_INDEX;
        admission->packets[index].hash_next = index + 1;
    }
    admission->packets[config->packets - 1].hash_next = NO_INDEX;
    for (uint32_t index = 0; index < config->commands; index++) {
        admission->commands[index].next = index + 1;
    }
    admission->commands[config->commands - 1].next = NO_INDEX;
    for (uint32_t index = 0; index <= config->normal_slots; index++) {
        admission->slots[index] = NO_INDEX;
    }
    admission->wait_head = NO_INDEX;
    admission->wait_tail = NO_INDEX;
    admission->stats.memory_bytes = memory;
    return admission;
}

bool fdm_kv_admission_destroy(FDMKV_Admission *admission)
{
    if (!admission) {
        return true;
    }
    if (admission->stats.packets || admission->stats.commands) {
        return false;
    }
    free(admission->retired);
    free(admission->slots);
    free(admission->buckets);
    free(admission->commands);
    free(admission->packets);
    free(admission);
    return true;
}

static void wait_remove(FDMKV_Admission *admission, uint32_t index)
{
    AdmissionPacket *packet = &admission->packets[index];
    if (packet->wait_prev == NO_INDEX) {
        admission->wait_head = packet->wait_next;
    } else {
        admission->packets[packet->wait_prev].wait_next = packet->wait_next;
    }
    if (packet->wait_next == NO_INDEX) {
        admission->wait_tail = packet->wait_prev;
    } else {
        admission->packets[packet->wait_next].wait_prev = packet->wait_prev;
    }
    packet->wait_prev = NO_INDEX;
    packet->wait_next = NO_INDEX;
    admission->stats.waiting_packets--;
}

FDMKV_AdmissionResult fdm_kv_admission_push(FDMKV_Admission *admission,
    const FDMKV_Identity_t *identity, uint64_t transfer_id,
    uint64_t descriptor_address, uint32_t wire_bytes,
    uint64_t offset, uint32_t bytes, void *request)
{
    if (!admission || !identity || !request || !transfer_id ||
        transfer_id == UINT64_MAX ||
        identity->session_id != admission->config.identity.session_id ||
        identity->generation != admission->config.identity.generation ||
        !descriptor_address || descriptor_address > UINT64_MAX -
            CEMU_FDM_KV_ADMISSION_BYTES ||
        wire_bytes < 512 || wire_bytes > admission->config.max_packet_bytes ||
        wire_bytes % 512 || !bytes || offset % 512 || bytes % 512 ||
        offset > wire_bytes || bytes > wire_bytes - offset) {
        return FDM_KV_ADMIT_INVALID;
    }
    if (admission->stats.failed) {
        return FDM_KV_ADMIT_FAILED;
    }
    uint32_t index = find_packet(admission, transfer_id);
    uint32_t retired = transfer_id % admission->config.identity_window;
    if (transfer_id <= admission->stats.retired_prefix) {
        return FDM_KV_ADMIT_INVALID;
    }
    if (transfer_id - admission->stats.retired_prefix > admission->config.identity_window) {
        return FDM_KV_ADMIT_ID_WINDOW;
    }
    if (admission->retired[retired / 8] & (1U << (retired % 8))) {
        return FDM_KV_ADMIT_INVALID;
    }
    if (index != NO_INDEX && (admission->packets[index].info.closed ||
        admission->packets[index].info.wire_bytes != wire_bytes ||
        admission->packets[index].info.descriptor_address != descriptor_address)) {
        return FDM_KV_ADMIT_INVALID;
    }
    if (admission->command_free == NO_INDEX ||
        admission->command_generation == UINT32_MAX ||
        (index == NO_INDEX && admission->packet_free == NO_INDEX)) {
        return FDM_KV_ADMIT_CAPACITY;
    }
    if (index == NO_INDEX) {
        /* 先确认两个池都有容量，再创建包；失败不能留下半个已接管请求。 */
        index = admission->packet_free;
        AdmissionPacket *packet = &admission->packets[index];
        admission->packet_free = packet->hash_next;
        *packet = (AdmissionPacket){
            .info = {.transfer_id = transfer_id, .descriptor_address = descriptor_address,
                     .wire_bytes = wire_bytes, .slot = NO_INDEX},
            .wait_prev = admission->wait_tail, .wait_next = NO_INDEX,
            .command_head = NO_INDEX, .command_tail = NO_INDEX,
        };
        uint32_t bucket = bucket_for(admission, transfer_id);
        packet->hash_next = admission->buckets[bucket];
        admission->buckets[bucket] = index;
        if (admission->wait_tail != NO_INDEX) {
            admission->packets[admission->wait_tail].wait_next = index;
        } else {
            admission->wait_head = index;
        }
        admission->wait_tail = index;
        admission->stats.packets++;
        admission->stats.waiting_packets++;
        if (admission->stats.packets > admission->stats.peak_packets) {
            admission->stats.peak_packets = admission->stats.packets;
        }
        if (admission->stats.waiting_packets > admission->stats.peak_waiting_packets) {
            admission->stats.peak_waiting_packets = admission->stats.waiting_packets;
        }
    }
    AdmissionPacket *packet = &admission->packets[index];
    uint32_t command_index = admission->command_free;
    AdmissionCommand *command = &admission->commands[command_index];
    admission->command_free = command->next;
    *command = (AdmissionCommand){
        .command = {
            .handle = ((uint64_t)++admission->command_generation << 32) | command_index,
            .transfer_id = transfer_id, .offset = offset, .bytes = bytes,
            .request = request, .slot = NO_INDEX,
        },
        .packet = index, .next = NO_INDEX,
    };
    if (packet->command_tail != NO_INDEX) {
        admission->commands[packet->command_tail].next = command_index;
    } else {
        packet->command_head = command_index;
    }
    packet->command_tail = command_index;
    packet->info.commands++;
    admission->stats.commands++;
    if (admission->stats.commands > admission->stats.peak_commands) {
        admission->stats.peak_commands = admission->stats.commands;
    }
    return packet->info.slot == NO_INDEX ? FDM_KV_ADMIT_WAIT : FDM_KV_ADMIT_OK;
}

bool fdm_kv_admission_info(const FDMKV_Admission *admission,
                           uint64_t transfer_id, FDMKV_AdmissionInfo *info)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || !info) {
        return false;
    }
    *info = admission->packets[index].info;
    return true;
}

FDMKV_AdmissionStats fdm_kv_admission_stats(const FDMKV_Admission *admission)
{
    return admission ? admission->stats : (FDMKV_AdmissionStats){0};
}

bool fdm_kv_admission_next(const FDMKV_Admission *admission,
                           uint32_t *cursor, FDMKV_AdmissionInfo *info)
{
    if (!admission || !cursor || !info) {
        return false;
    }
    while (*cursor < admission->config.packets) {
        const AdmissionPacket *packet = &admission->packets[(*cursor)++];
        if (packet->info.transfer_id) {
            *info = packet->info;
            return true;
        }
    }
    return false;
}

bool fdm_kv_admission_schedule(FDMKV_Admission *admission,
    FDMKV_RescueEligible eligible, void *opaque, FDMKV_AdmissionInfo *info)
{
    if (!admission || !info || admission->stats.failed || admission->wait_head == NO_INDEX) {
        return false;
    }
    uint32_t index = admission->wait_head;
    uint32_t slot;
    for (slot = 0; slot < admission->config.normal_slots; slot++) {
        if (admission->slots[slot] == NO_INDEX) {
            break;
        }
    }
    if (slot == admission->config.normal_slots) {
        /* 最后一个槽专供补洞；资格由所有相关流及暂存页保障共同决定。 */
        if (!eligible || admission->slots[slot] != NO_INDEX) {
            return false;
        }
        while (index != NO_INDEX) {
            AdmissionPacket *packet = &admission->packets[index];
            if (packet->info.descriptor_valid &&
                packet->descriptor.operation == FDM_KV_OP_APPEND &&
                eligible(opaque, &packet->descriptor)) {
                break;
            }
            index = packet->wait_next;
        }
        if (index == NO_INDEX) {
            return false;
        }
    }
    wait_remove(admission, index);
    admission->slots[slot] = index;
    admission->packets[index].info.slot = slot;
    *info = admission->packets[index].info;
    return true;
}

bool fdm_kv_admission_descriptor_begin(FDMKV_Admission *admission,
                                      FDMKV_AdmissionInfo *info)
{
    if (!admission || !info || admission->stats.failed) {
        return false;
    }
    for (uint32_t index = admission->wait_head; index != NO_INDEX;
         index = admission->packets[index].wait_next) {
        FDMKV_AdmissionInfo *candidate = &admission->packets[index].info;
        if (!candidate->descriptor_reading && !candidate->descriptor_valid) {
            candidate->descriptor_reading = true;
            admission->stats.descriptor_reads++;
            *info = *candidate;
            return true;
        }
    }
    return false;
}

bool fdm_kv_admission_descriptor_end(FDMKV_Admission *admission,
    uint64_t transfer_id, const void *wire, size_t bytes)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || !admission->packets[index].info.descriptor_reading) {
        return false;
    }
    AdmissionPacket *packet = &admission->packets[index];
    packet->info.descriptor_reading = false;
    if (admission->stats.failed ||
        !fdm_kv_admission_decode(wire, bytes, &admission->config.identity,
            &admission->config.geometry, transfer_id, packet->info.wire_bytes,
            &packet->descriptor)) {
        admission->stats.failed = true;
        return false;
    }
    packet->info.descriptor_valid = true;
    return true;
}

bool fdm_kv_admission_pop(FDMKV_Admission *admission,
                         uint64_t transfer_id, FDMKV_AdmissionCommand *command)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || !command) {
        return false;
    }
    AdmissionPacket *packet = &admission->packets[index];
    if (packet->command_head == NO_INDEX ||
        (packet->info.slot == NO_INDEX && !admission->stats.failed)) {
        return false;
    }
    AdmissionCommand *pending = &admission->commands[packet->command_head];
    packet->command_head = pending->next;
    if (packet->command_head == NO_INDEX) {
        packet->command_tail = NO_INDEX;
    }
    pending->next = NO_INDEX;
    /* 出队仅表示交给接收路径，DMA／延迟 CQE 期间仍保留命令引用。 */
    pending->active = true;
    pending->command.slot = packet->info.slot;
    pending->command.cancelled = admission->stats.failed;
    *command = pending->command;
    return true;
}

bool fdm_kv_admission_match_header(FDMKV_Admission *admission,
    uint64_t transfer_id, const FDMKV_AppendHeader_t *header)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || !header || admission->stats.failed) {
        return false;
    }
    AdmissionPacket *packet = &admission->packets[index];
    /* 普通槽可能没有预读描述；其包头仍须由接收层完整校验后才能调用这里。 */
    return !packet->info.descriptor_reading &&
        header->session_id == admission->config.identity.session_id &&
        header->generation == admission->config.identity.generation &&
        header->wire_bytes == packet->info.wire_bytes &&
        (!packet->info.descriptor_valid ||
         fdm_kv_admission_matches_header(&packet->descriptor, header));
}

bool fdm_kv_admission_complete(FDMKV_Admission *admission, uint64_t handle)
{
    uint32_t index = (uint32_t)handle;
    if (!admission || index >= admission->config.commands) {
        return false;
    }
    AdmissionCommand *command = &admission->commands[index];
    if (!command->active || command->command.handle != handle) {
        return false;
    }
    admission->packets[command->packet].info.commands--;
    admission->stats.commands--;
    command->active = false;
    command->next = admission->command_free;
    admission->command_free = index;
    return true;
}

bool fdm_kv_admission_close(FDMKV_Admission *admission, uint64_t transfer_id)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || admission->packets[index].command_head != NO_INDEX ||
        admission->packets[index].info.slot == NO_INDEX ||
        admission->packets[index].info.closed) {
        return false;
    }
    admission->packets[index].info.closed = true;
    return true;
}

bool fdm_kv_admission_pin(FDMKV_Admission *admission, uint64_t transfer_id)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || admission->stats.failed ||
        admission->packets[index].info.leases == UINT32_MAX) {
        return false;
    }
    admission->packets[index].info.leases++;
    return true;
}

bool fdm_kv_admission_unpin(FDMKV_Admission *admission, uint64_t transfer_id)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX || !admission->packets[index].info.leases) {
        return false;
    }
    admission->packets[index].info.leases--;
    return true;
}

bool fdm_kv_admission_retire(FDMKV_Admission *admission, uint64_t transfer_id)
{
    uint32_t index = find_packet(admission, transfer_id);
    if (index == NO_INDEX) {
        return false;
    }
    AdmissionPacket *packet = &admission->packets[index];
    if ((!packet->info.closed && !admission->stats.failed) ||
        packet->info.commands || packet->info.leases || packet->info.descriptor_reading) {
        return false;
    }
    if (packet->info.slot == NO_INDEX) {
        wait_remove(admission, index);
    } else {
        admission->slots[packet->info.slot] = NO_INDEX;
    }
    uint32_t *link = &admission->buckets[bucket_for(admission, transfer_id)];
    while (*link != index) {
        link = &admission->packets[*link].hash_next;
    }
    *link = packet->hash_next;
    packet->info.transfer_id = 0;
    packet->hash_next = admission->packet_free;
    admission->packet_free = index;
    admission->stats.packets--;
    uint32_t bit = transfer_id % admission->config.identity_window;
    /* 这是传输 ID 的退休位图，不是用于推进 accepted 的 token 完成位图。 */
    admission->retired[bit / 8] |= 1U << (bit % 8);
    while (admission->stats.retired_prefix < UINT64_MAX - 1) {
        bit = (admission->stats.retired_prefix + 1) % admission->config.identity_window;
        if (!(admission->retired[bit / 8] & (1U << (bit % 8)))) {
            break;
        }
        admission->retired[bit / 8] &= ~(1U << (bit % 8));
        admission->stats.retired_prefix++;
    }
    return true;
}

void fdm_kv_admission_fail(FDMKV_Admission *admission)
{
    if (admission) {
        admission->stats.failed = true;
    }
}
