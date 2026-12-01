#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <linux/fdm_ssd_sink.h>
#include <linux/cemu_fdm.h>

int main(void)
{
    const size_t payload = 3 * 4096;
    struct fdm_ssd_input_config config = {7, 1, 512 + payload, 4608, 128, 2, 2, 0};
    int fd = open("/mnt/input", O_WRONLY | O_DIRECT);
    assert(fd >= 0 && ioctl(fd, FDM_SSD_CONFIG_INPUT, &config) == 0);
    unsigned char *base;
    assert(!posix_memalign((void **)&base, 4096, 4096 + payload));
    unsigned char *wire = base + 4096 - 512;
    for (unsigned packet = 1; packet <= 2; packet++) {
        struct cemu_fdm_packet_header header = {
            .magic = 0x31564b46, .version = 2, .header_bytes = 512, .operation = 1,
            .session_id = 7, .generation = 1, .request_id = packet, .wire_bytes = 512 + payload,
            .payload_bytes = payload, .layer = packet, .head_count = 1, .token_count = 24,
            .batch_count = 1,
        };
        memset(wire, 0, 512);
        memcpy(wire, &header, sizeof(header));
        for (unsigned page = 0; page < 3; page++)
            memset(wire + 512 + page * 4096, packet * 16 + page, 4096);
        assert(pwrite(fd, wire, 512 + payload, 0) == (ssize_t)(512 + payload));
    }
    free(base);
    assert(!close(fd));
    return 0;
}
