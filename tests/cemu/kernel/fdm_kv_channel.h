#ifndef CEMU_FDM_KV_CHANNEL_H
#define CEMU_FDM_KV_CHANNEL_H

#include "../../../hw/femu/fdm_kv_fragment_aggregate.h"

/* 链只保存页号；半页可直接按 token 读，到满页或最终 DRAIN 才转置。 */
typedef struct FDMKV_ChannelQueue {
    uint32_t first, last;
} FDMKV_ChannelQueue;

static inline void fdm_kv_queue_transpose(FDMKV_Buffer_t *buffer,
    FDMKV_ChannelQueue *queue, uint32_t index)
{
    if (queue->last) {
        buffer->staged[queue->last].coordinate.transpose_link = index;
    } else {
        queue->first = index;
    }
    buffer->staged[index].coordinate.transpose_link = UINT32_MAX;
    queue->last = index;
}

typedef long long (*FDMKV_DeferredFragment)(void *, FDMKV_FragmentProgress *, FDMKV_ChannelQueue *);
typedef bool (*FDMKV_TransposePage)(FDMKV_Buffer_t *, FDMKV_FragmentProgress *,
    FDMKV_ChannelQueue *, uint32_t *, void (*)(void *, bool), void *);

#endif
