#include "qemu/osdep.h"
#include "hw/femu/nvme.h"

uint16_t dma_write_prp(FemuCtrl *ctrl, uint8_t *destination, uint32_t bytes,
                        uint64_t prp1, uint64_t prp2)
{
    g_assert_not_reached();
    return NVME_INTERNAL_DEV_ERROR;
}
