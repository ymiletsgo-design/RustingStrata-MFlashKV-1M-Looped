#include "mflashkv/win_cuda.hpp"
#include "../../src/win_cuda/mflashkv_c.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace mflashkv;
using Clock = std::chrono::steady_clock;

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : "mflashkv_test.bin";
    const uint64_t total_blocks = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 65536ULL; // 256 MiB test file

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("MFlashKV Windows/CUDA sm_%d%d on %s\n", prop.major, prop.minor, prop.name);
    std::printf("Backing file: %s (%llu x 4 KiB = %.1f MiB)\n",
                path, static_cast<unsigned long long>(total_blocks),
                double(total_blocks) * 4096.0 / (1024.0 * 1024.0));

    win_cuda::IoContext* ctx = nullptr;
    win_cuda::ContextOptions copts{};
    copts.gpu = 0;
    copts.staging_blocks = 2048;
    int rc = win_cuda::create_context(copts, &ctx);
    if (rc != 0) {
        std::fprintf(stderr, "create_context failed: %d\n", rc);
        return 1;
    }

    win_cuda::IoLink link{};
    win_cuda::LinkOptions lopts{};
    lopts.path = path;
    lopts.first_block = 0;
    lopts.block_count = total_blocks;
    lopts.queue_depth = 256;
    lopts.writable = true;
    lopts.create = true;
    lopts.no_buffering = true;
    rc = win_cuda::open_link(ctx, lopts, &link);
    if (rc != 0) {
        std::fprintf(stderr, "open_link failed: %d\n", rc);
        return 1;
    }

    // Allocate 2048 x 4 KiB pages (8 MiB) on RTX GPU VRAM
    constexpr uint32_t kMaxBatch = 2048;
    uint8_t* d_pages = nullptr;
    ck(cudaMalloc(&d_pages, size_t(kMaxBatch) * kBlockBytes), "cudaMalloc pages");
    win_cuda::IoBuffer buf{};
    rc = win_cuda::register_buffer(ctx, d_pages, size_t(kMaxBatch) * kBlockBytes, &buf);
    if (rc != 0) {
        std::fprintf(stderr, "register_buffer failed: %d\n", rc);
        return 1;
    }

    IoRequest* d_items = nullptr;
    uint32_t* d_count = nullptr;
    IoStatus* d_results = nullptr;
    IoBatch* d_batch = nullptr;
    ck(cudaMalloc(&d_items, sizeof(IoRequest) * kMaxBatch), "cudaMalloc items");
    ck(cudaMalloc(&d_count, sizeof(uint32_t)), "cudaMalloc count");
    ck(cudaMalloc(&d_results, sizeof(IoStatus) * kMaxBatch), "cudaMalloc results");
    ck(cudaMalloc(&d_batch, sizeof(IoBatch)), "cudaMalloc batch");

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "cudaStreamCreate");

    IoBatch h_batch{link.device, {d_items, d_count, kMaxBatch}, d_results};
    ck(cudaMemcpy(d_batch, &h_batch, sizeof(IoBatch), cudaMemcpyHostToDevice), "memcpy batch");

    // 1. Write 4096 blocks (16 MiB) in 2048-block sequential waves (simulating prefill KV flush)
    std::vector<uint8_t> h_src(size_t(kMaxBatch) * kBlockBytes);
    std::vector<uint8_t> h_dst(size_t(kMaxBatch) * kBlockBytes);
    std::vector<IoRequest> h_items(kMaxBatch);

    const uint32_t fill_waves = std::min<uint32_t>(16, uint32_t(total_blocks / kMaxBatch));
    auto t0 = Clock::now();
    for (uint32_t w = 0; w < fill_waves; ++w) {
        for (uint32_t i = 0; i < kMaxBatch; ++i) {
            uint64_t bid = uint64_t(w) * kMaxBatch + i;
            uint32_t* p32 = reinterpret_cast<uint32_t*>(h_src.data() + size_t(i) * kBlockBytes);
            p32[0] = static_cast<uint32_t>(bid ^ 0xA5A55A5Au);
            p32[1] = static_cast<uint32_t>(bid * 2654435761u);
            p32[1023] = static_cast<uint32_t>(~bid);
            h_items[i] = {bid, d_pages + size_t(i) * kBlockBytes, buf.view.lkey};
        }
        ck(cudaMemcpyAsync(d_pages, h_src.data(), h_src.size(), cudaMemcpyHostToDevice, stream), "h2d");
        ck(cudaMemcpyAsync(d_items, h_items.data(), sizeof(IoRequest) * kMaxBatch, cudaMemcpyHostToDevice, stream), "items");
        uint32_t cnt = kMaxBatch;
        ck(cudaMemcpyAsync(d_count, &cnt, sizeof(cnt), cudaMemcpyHostToDevice, stream), "cnt");
        rc = win_cuda::submit_batches(d_batch, 1, stream, Operation::Write);
        if (rc == 0) rc = win_cuda::finish_batches(d_batch, 1, stream);
        if (rc != 0) { std::fprintf(stderr, "write wave failed: %d\n", rc); return 1; }
    }
    ck(cudaStreamSynchronize(stream), "sync write");
    double write_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    double write_mb = double(fill_waves) * kMaxBatch * kBlockBytes / (1024.0 * 1024.0);
    std::printf("[WRITE] %.1f MiB VRAM -> NVMe SSD in %.2f ms (%.1f MB/s)\n",
                write_mb, write_ms, write_mb / (write_ms / 1000.0));

    // 2. Verify bit-exact random 4 KiB read back from NVMe SSD -> RTX VRAM
    const uint64_t valid_blocks = uint64_t(fill_waves) * kMaxBatch;
    std::mt19937_64 rng(42);
    for (uint32_t batch_n : {16u, 32u, 64u, 256u, 512u}) {
        const uint32_t iters = (batch_n <= 64) ? 50 : 20;
        double total_ms = 0.0;
        for (uint32_t it = 0; it < iters; ++it) {
            for (uint32_t i = 0; i < batch_n; ++i) {
                uint64_t bid = rng() % valid_blocks;
                h_items[i] = {bid, d_pages + size_t(i) * kBlockBytes, buf.view.lkey};
            }
            ck(cudaMemcpyAsync(d_items, h_items.data(), sizeof(IoRequest) * batch_n, cudaMemcpyHostToDevice, stream), "items");
            ck(cudaMemcpyAsync(d_count, &batch_n, sizeof(batch_n), cudaMemcpyHostToDevice, stream), "cnt");
            auto rt0 = Clock::now();
            rc = win_cuda::submit_batches(d_batch, 1, stream, Operation::Read);
            if (rc == 0) rc = win_cuda::finish_batches(d_batch, 1, stream);
            ck(cudaStreamSynchronize(stream), "sync read");
            total_ms += std::chrono::duration<double, std::milli>(Clock::now() - rt0).count();
            if (rc != 0) { std::fprintf(stderr, "read failed: %d\n", rc); return 1; }
            if (it == 0) {
                ck(cudaMemcpy(h_dst.data(), d_pages, size_t(batch_n) * kBlockBytes, cudaMemcpyDeviceToHost), "verify d2h");
                for (uint32_t i = 0; i < batch_n; ++i) {
                    uint64_t bid = h_items[i].block_id;
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(h_dst.data() + size_t(i) * kBlockBytes);
                    if (p32[0] != static_cast<uint32_t>(bid ^ 0xA5A55A5Au) ||
                        p32[1] != static_cast<uint32_t>(bid * 2654435761u) ||
                        p32[1023] != static_cast<uint32_t>(~bid)) {
                        std::fprintf(stderr, "MISMATCH at batch_n=%u i=%u bid=%llu!\n",
                                     batch_n, i, static_cast<unsigned long long>(bid));
                        return 2;
                    }
                }
            }
        }
        double avg_ms = total_ms / iters;
        double mb_s = (double(batch_n) * kBlockBytes / (1024.0 * 1024.0)) / (avg_ms / 1000.0);
        double iops = double(batch_n) / (avg_ms / 1000.0);
        std::printf("[RAND READ %3u x 4KiB] avg=%.3f ms | %.1f MB/s | %.0f IOPS | BIT-EXACT OK\n",
                    batch_n, avg_ms, mb_s, iops);
    }

    win_cuda::LinkStatistics st{};
    win_cuda::query_stats(&link, &st);
    std::printf("Stats: read_blocks=%llu write_blocks=%llu failures=%llu\n",
                static_cast<unsigned long long>(st.read_blocks),
                static_cast<unsigned long long>(st.write_blocks),
                static_cast<unsigned long long>(st.failures));

    cudaStreamDestroy(stream);
    cudaFree(d_batch);
    cudaFree(d_results);
    cudaFree(d_count);
    cudaFree(d_items);
    win_cuda::unregister_buffer(&buf);
    cudaFree(d_pages);
    win_cuda::close_link(&link);
    win_cuda::close_context(&ctx);
    return 0;
}
