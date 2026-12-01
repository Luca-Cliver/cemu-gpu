/* 只编入微测的独立 .so，不改变绑定 ABI 或生产算子的线程数。 */
#include <glib.h>
#include <stdio.h>
#include <time.h>

typedef struct {
    uint64_t layer, token, vectors, prepare, copy, publish;
#ifdef KV_REFRESH_PROBE
    RefreshProbe refresh;
#endif
} BenchSample;

typedef struct {
    GArray *plan, *samples;
    const uint8_t *source;
    uint64_t session, first_vector, plane_vectors, heads, batches;
    size_t width;
    GMutex lock;
    GCond start, done;
    uint64_t epoch;
    unsigned pending;
    bool stopping;
} BenchContext;

typedef struct {
    BenchContext *context;
    unsigned lane;
} BenchWorker;

static _Thread_local BenchContext *bench_context;

static uint64_t bench_now(void)
{
    struct timespec stamp;
    clock_gettime(CLOCK_MONOTONIC, &stamp);
    return (uint64_t)stamp.tv_sec * 1000000000 + stamp.tv_nsec;
}

static void bench_copy(BenchContext *ctx, unsigned lane)
{
    /* 以包内行划分 K 和 V；若块层切片，只复制与本片相交的向量。 */
    uint64_t first = ctx->batches * lane / KV_BENCH_THREADS * ctx->heads;
    uint64_t limit = ctx->batches * (lane + 1) / KV_BENCH_THREADS * ctx->heads;
    DecodeVector *plan = (void *)ctx->plan->data;
    for (unsigned plane = 0; plane < 2; plane++) {
        uint64_t base = plane * ctx->plane_vectors;
        uint64_t begin = MAX(ctx->first_vector, base + first);
        uint64_t end = MIN(ctx->first_vector + ctx->plan->len, base + limit);
        for (uint64_t vector = begin; vector < end; vector++) {
            uint64_t local = vector - ctx->first_vector;
            memcpy(plan[local].destination, ctx->source + local * ctx->width, ctx->width);
        }
    }
}

static gpointer bench_worker(gpointer opaque)
{
    BenchWorker *worker = opaque;
    BenchContext *ctx = worker->context;
    uint64_t seen = 0;
    g_mutex_lock(&ctx->lock);
    while (!ctx->stopping) {
        if (ctx->epoch == seen) {
            g_cond_wait(&ctx->start, &ctx->lock);
            continue;
        }
        seen = ctx->epoch;
        g_mutex_unlock(&ctx->lock);
        bench_copy(ctx, worker->lane);
        g_mutex_lock(&ctx->lock);
        if (--ctx->pending == 0) {
            g_cond_signal(&ctx->done);
        }
    }
    g_mutex_unlock(&ctx->lock);
    return NULL;
}

static void bench_dispatch(BenchContext *ctx)
{
    if (KV_BENCH_THREADS > 1) {
        g_mutex_lock(&ctx->lock);
        ctx->pending = KV_BENCH_THREADS - 1;
        ctx->epoch++;
        g_cond_broadcast(&ctx->start);
        g_mutex_unlock(&ctx->lock);
    }
    bench_copy(ctx, 0);
    if (KV_BENCH_THREADS > 1) {
        g_mutex_lock(&ctx->lock);
        while (ctx->pending) {
            g_cond_wait(&ctx->done, &ctx->lock);
        }
        g_mutex_unlock(&ctx->lock);
    }
}

static long long bench_decode(FDMKV_Buffer_t *buffer, FDMKV_FragmentProgress *progress,
                              FDMKV_ChannelQueue *queue, FDMKV_FragmentCursor *cursor)
{
    BenchContext *ctx = bench_context;
    uint64_t start = bench_now();
    const FDMKV_Fragment *fragment = &cursor->fragment;
    ctx->session = fragment->session_id;
    ctx->width = cursor->vector_bytes;
    ctx->source = buffer->input + CEMU_FDM_KV_FRAGMENT_HEADER_BYTES;
    ctx->first_vector = cursor->next / ctx->width;
    ctx->heads = fragment->head_count;
    ctx->batches = fragment->batch_count;
    ctx->plane_vectors = ctx->heads * ctx->batches;
    g_array_set_size(ctx->plan, fragment->payload_length / ctx->width);
    DecodeVector *plan = (void *)ctx->plan->data;
    if (ctx->plan->len > UINT64_MAX - buffer->stats.appended_head_tokens) {
        return FDM_KV_AGGREGATE_INVALID;
    }
    for (unsigned index = 0; index < ctx->plan->len;) {
        DecodeRow row;
        if (!next_decode_row(buffer, cursor, &row) || row.heads > ctx->plan->len - index) {
            return FDM_KV_AGGREGATE_INVALID;
        }
        for (uint32_t offset = 0; offset < row.heads; offset++, index++) {
            long long status = prepare_decode_vector(buffer, progress, &row, offset, &plan[index]);
            if (status != FDM_KV_AGGREGATE_OK) {
                return status;
            }
        }
    }
    buffer->receive->state = FDM_KV_RX_AGGREGATING;
    uint64_t prepared = bench_now();
    bench_dispatch(ctx);
    uint64_t copied = bench_now();
    BenchSample sample = {.layer = fragment->layer, .token = fragment->token_first,
        .vectors = ctx->plan->len, .prepare = prepared - start, .copy = copied - prepared};
#ifdef KV_REFRESH_PROBE
    refresh_probe = &sample.refresh;
#endif
    uint64_t paired = 0;
    for (unsigned index = 0; index < ctx->plan->len; index++) {
        if (!publish_decode_vector(buffer, progress, queue, &plan[index], &paired)) {
#ifdef KV_REFRESH_PROBE
            refresh_probe = NULL;
#endif
            buffer->receive->state = FDM_KV_RX_FAILED;
            buffer->stats.appended_head_tokens += paired;
            return FDM_KV_AGGREGATE_INVALID;
        }
    }
    buffer->stats.appended_head_tokens += paired;
    sample.publish = bench_now() - copied;
#ifdef KV_REFRESH_PROBE
    refresh_probe = NULL;
#endif
    g_array_append_val(ctx->samples, sample);
    return FDM_KV_AGGREGATE_OK;
}

static bool bench_save(BenchContext *ctx)
{
    const char *trace = g_getenv("CEMU_FDM_IO_TRACE");
    if (!trace || !*trace || !ctx->samples->len) {
        return false;
    }
    char *path = g_strdup_printf("%s.%" G_GUINT64_FORMAT ".copy.csv", trace, ctx->session);
    FILE *out = fopen(path, "wx");
    g_free(path);
    if (!out) {
        return false;
    }
    fputs("threads,layer,token,vectors,prepare_ns,copy_join_ns,publish_ns", out);
#ifdef KV_REFRESH_PROBE
    static const char *const names[] = {
        [FDM_KV_TOKEN_K] = "token_k", [FDM_KV_CHANNEL_K] = "channel_k", [FDM_KV_TOKEN_V] = "token_v"
    };
    fputs(",refresh_calls,refresh_unchanged", out);
    for (unsigned kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
        fprintf(out, ",%s_lookups,%s_trailing,%s_advanced,%s_tokens",
                names[kind], names[kind], names[kind], names[kind]);
    }
#endif
    fputc('\n', out);
    for (unsigned index = 0; index < ctx->samples->len; index++) {
        BenchSample row = g_array_index(ctx->samples, BenchSample, index);
        fprintf(out, "%u,%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT
                ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT,
                (unsigned)KV_BENCH_THREADS, row.layer, row.token, row.vectors, row.prepare, row.copy, row.publish);
#ifdef KV_REFRESH_PROBE
        fprintf(out, ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT, row.refresh.calls, row.refresh.unchanged);
        for (unsigned kind = 0; kind < CEMU_FDM_KV_KIND_COUNT; kind++) {
            RefreshKind counts = row.refresh.kinds[kind];
            fprintf(out, ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT ",%" G_GUINT64_FORMAT,
                    counts.lookups, counts.trailing, counts.advanced, counts.tokens);
        }
#endif
        fputc('\n', out);
    }
    bool ok = !ferror(out);
    return fclose(out) == 0 && ok;
}

static int bench_service(const FDMKV_ServiceRuntime *runtime,
                         int (*service)(const FDMKV_ServiceRuntime *))
{
    BenchContext ctx = {0};
    BenchWorker workers[KV_BENCH_THREADS];
    GThread *threads[KV_BENCH_THREADS] = {0};
    ctx.plan = g_array_new(FALSE, FALSE, sizeof(DecodeVector));
    ctx.samples = g_array_new(FALSE, FALSE, sizeof(BenchSample));
    g_mutex_init(&ctx.lock);
    g_cond_init(&ctx.start);
    g_cond_init(&ctx.done);
    int status = -1;
    for (unsigned lane = 1; lane < KV_BENCH_THREADS; lane++) {
        workers[lane] = (BenchWorker){&ctx, lane};
        threads[lane] = g_thread_try_new("kv-bench-copy", bench_worker, &workers[lane], NULL);
        if (!threads[lane]) {
            goto stop;
        }
    }
    bench_context = &ctx;
    status = service(runtime);
    bench_context = NULL;
stop:
    g_mutex_lock(&ctx.lock);
    ctx.stopping = true;
    g_cond_broadcast(&ctx.start);
    g_mutex_unlock(&ctx.lock);
    for (unsigned lane = 1; lane < KV_BENCH_THREADS && threads[lane]; lane++) {
        g_thread_join(threads[lane]);
    }
    if (!status && !bench_save(&ctx)) {
        fprintf(stderr, "KV copy benchmark: incomplete stage report\n");
    }
    g_array_free(ctx.plan, TRUE);
    g_array_free(ctx.samples, TRUE);
    g_cond_clear(&ctx.done);
    g_cond_clear(&ctx.start);
    g_mutex_clear(&ctx.lock);
    return status;
}
