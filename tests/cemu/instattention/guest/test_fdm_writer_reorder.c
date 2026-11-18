/* 复用接收／算子夹具；这里替换成生产 writer 的 drain 和完成回调。 */
#define CEMU_TEST_REAL_WRITER
int consume_fixture_main(int argc, char **argv);
#define main consume_fixture_main
#include "test_fdm_consume.c"
#undef main
#include "hw/femu/fdm_kv_writer.c"

void fdm_kv_async_notify_locked(FDMKV_Binding_t *binding)
{
    fixture->notifications++;
}

static void flush_ready(FDMKV_Writer_t *writer, uint8_t *backing, bool cancelled)
{
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    for (uint32_t domain = 0; domain < buffer->domains; domain++) {
        FDMKV_BlockQueue_t *block = &buffer->blocks[domain];
        while (block->first) {
            uint32_t page_index = block->first;
            FDMKV_StagedPage_t *page = &buffer->staged[page_index];
            assert(page->ready);
            memcpy(backing + page->key * 4096, fdm_kv_page_data(buffer, page_index), 4096);
            block->first = page->next;
            if (!--block->count) {
                block->last = 0;
            }
            page->next = 0;
            uint32_t slot = buffer->free_writeback;
            assert(slot);
            buffer->free_writeback = buffer->writebacks[slot].next;
            buffer->writebacks[slot] = (FDMKV_Writeback_t){ .first = page_index,
                .count = 1, .active = 1, .deadline_ns = 200 };
            buffer->stats.inflight_blocks++;
            FDMKV_Completion_t completion = { .index = slot };
            completion.request.internal_owner = writer;
            /* 数据传输和完成投递由夹具替代；回收、committed、sealed 用真实实现。 */
            complete_writeback(&completion.request, cancelled);
            if (cancelled) {
                return;
            }
        }
    }
}

static void finish_packet(uint32_t command_index)
{
    for (uint32_t step = 0; step < 64 && !fixture->completed[command_index]; step++) {
        pump(100);
        consume(100);
        pump(100);
    }
    assert(fixture->completed[command_index]);
    assert(fixture->requests[command_index].status == NVME_SUCCESS);
}

static void test_committed(void)
{
    setup();
    FDMKV_Writer_t writer = { .binding = &fixture->binding };
    g_cond_init(&writer.wake);
    fixture->binding.writer = &writer;
    FDMKV_Buffer_t *buffer = fixture->binding.buffer;
    uint8_t *backing = g_malloc0(buffer->layout.total_pages * 4096);
    packet(2, 0, 1, 256, 256);
    submit(0, 2, 0, fixture->descriptors[2].wire_bytes);
    finish_packet(0);
    assert(!fdm_kv_writer_drain(&fixture->binding));
    assert(!buffer->draining && !buffer->failed);
    flush_ready(&writer, backing, false);
    assert(!buffer->head_states[0].accepted);
    assert(!fdm_kv_reorder_drain_valid(buffer, fixture->binding.reorder));
    packet(1, 0, 1, 0, 256);
    submit(1, 1, 0, fixture->descriptors[1].wire_bytes);
    finish_packet(1);
    assert(buffer->head_states[0].accepted == 512);
    for (uint32_t kind = 0; kind < 3; kind++) {
        assert(!buffer->head_states[0].committed[kind]);
    }
    flush_ready(&writer, backing, false);
    assert(!buffer->stats.staged_pages && buffer->free_pages == buffer->pool_pages);
    for (uint32_t kind = 0; kind < 3; kind++) {
        assert(buffer->head_states[0].committed[kind] == 512);
        for (uint32_t token = 0; token < 512; token++) {
            for (uint32_t channel = 0; channel < 128; channel++) {
                FDMKV_Coordinate_t coordinate = { .kind = kind, .token = token, .channel = channel };
                uint64_t key = page_key(buffer, &coordinate);
                uint64_t offset = kind == FDM_KV_CHANNEL_K ?
                    ((channel % 8) * buffer->layout.channel_group_tokens +
                     token % buffer->layout.channel_group_tokens) * 2 :
                    (token % buffer->layout.token_group_tokens) * buffer->row_bytes + channel * 2;
                assert(backing[key * 4096 + offset] == (token < 256 ? 1 : 2));
                assert(backing[key * 4096 + offset + 1] == (token < 256 ? 1 : 2));
            }
        }
    }
    assert(fdm_kv_writer_drain(&fixture->binding) && buffer->sealed);
    fixture->binding.writer = NULL;
    g_cond_clear(&writer.wake);
    g_free(backing);
    teardown();
}

static void test_partial_and_cancel(void)
{
    for (uint32_t cancel = 0; cancel < 2; cancel++) {
        setup();
        FDMKV_Writer_t writer = { .binding = &fixture->binding };
        g_cond_init(&writer.wake);
        fixture->binding.writer = &writer;
        FDMKV_Buffer_t *buffer = fixture->binding.buffer;
        uint8_t *backing = g_malloc0(buffer->layout.total_pages * 4096);
        packet(1, 0, 1, 0, 1);
        submit(0, 1, 0, 1024);
        finish_packet(0);
        drain_packet(2);
        submit(1, 2, 0, 512);
        pump(100);
        assert(consume(100) == FDM_KV_SERVICE_IDLE);
        assert(buffer->draining && !buffer->sealed && !fixture->completed[1]);
        uint64_t staged = buffer->stats.staged_pages;
        flush_ready(&writer, backing, cancel);
        if (cancel) {
            assert(buffer->failed && !buffer->sealed && buffer->stats.staged_pages == staged);
            for (uint32_t kind = 0; kind < 3; kind++) {
                assert(!buffer->head_states[0].committed[kind]);
            }
        } else {
            assert(buffer->sealed && !buffer->stats.staged_pages);
            for (uint32_t kind = 0; kind < 3; kind++) {
                assert(buffer->head_states[0].committed[kind] == 1);
            }
        }
        consume(200);
        pump(200);
        assert(fixture->completed[1]);
        assert((fixture->requests[1].status != NVME_SUCCESS) == !!cancel);
        fixture->binding.writer = NULL;
        g_cond_clear(&writer.wake);
        g_free(backing);
        teardown();
    }
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    aggregate = dlsym(library, "fdm_kv_aggregate_reorder_profile_v1");
    rescue = dlsym(library, "fdm_kv_rescue_reserve_v1");
    assert(aggregate && rescue);
    test_committed();
    test_partial_and_cancel();
    dlclose(library);
    puts("PASS: production writer completion, reordered committed, partial drain and cancellation");
    return 0;
}
