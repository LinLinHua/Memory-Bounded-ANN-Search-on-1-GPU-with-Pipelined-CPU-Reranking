// cuVS IVF-RaBitQ baseline (HS). cuVS has no Python binding for it yet, so this is C++.
//
// Same job and CSV columns as src/cuvs_baseline.py: return C candidates per query, then recall
// after an exact rerank on the CPU (not timed). Timing follows docs/measurement.md: each timed
// search starts from the queries in pinned host memory, uploads each batch, and copies the
// candidates back to the host (--transfer 1, the default). --transfer 0 keeps the queries on
// the GPU before timing starts (the timing before Nov 25).
//
//   bits_per_dim 1      1 bit per dimension (binary RaBitQ, like our 1-bit codes)
//   bits_per_dim 2..9   extended RaBitQ with more bits per dimension (4 = our 4-bit size)
//
// Device memory comes from cudaMemGetInfo: gpu_index_mb is what the index holds after build,
// gpu_peak_mb the most seen during one extra, untimed search (sampled every 0.1 ms), both
// above the baseline taken after the CUDA context and cuVS handle exist, so cuVS's workspace is
// counted (--warmup 1 builds a throwaway index first; that keeps ~640 MB of workspace out of the
// numbers, so it is for the ablation only). Run it with
// CUDA_MODULE_LOADING=EAGER so the kernels' code is in that baseline, as for Faiss.
//
// Usage:
//   cuvs_rabitq_bench --base B --query Q --gt G --nlist 1024 [--bits 1,2,3,4]
//                     [--nprobe 16,32,64] [--C 100,1000] [--batch 0] [--reps 5] [--transfer 1]
//                     [--mode quant4|quant8|lut16|lut32] [--csv results/cuvs_rabitq_sift.csv]

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <thread>
#include <unordered_set>
#include <vector>

#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <cuvs/version_config.h>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include "cli_utils.h"
#include "cpu_rerank.h"
#include "dataset_io.h"

namespace rq = cuvs::neighbors::ivf_rabitq;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double kMB = 1 << 20;

#define CUDA_OK(x)                                                                         \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_));           \
    } while (0)

double used_mb() {
    size_t free = 0, total = 0;
    CUDA_OK(cudaMemGetInfo(&free, &total));
    return (total - free) / kMB;
}

// Runs fn() while another thread samples device memory; returns the highest reading (MB).
template <typename F>
double peak_during(F fn) {
    std::atomic<bool> done{false};
    std::atomic<double> peak{used_mb()};
    std::thread sampler([&] {
        cudaSetDevice(0);
        while (!done) {
            double u = used_mb(), p = peak.load();
            while (u > p && !peak.compare_exchange_weak(p, u)) {}
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });
    try {
        fn();
    } catch (...) {
        done = true;
        sampler.join();
        throw;
    }
    done = true;
    sampler.join();
    return std::max(peak.load(), used_mb());
}

double recall_at_10(const std::vector<int64_t>& ids, int64_t width, const std::vector<int32_t>& gt,
                    int64_t kgt, int64_t nq) {
    int64_t hits = 0;
    for (int64_t q = 0; q < nq; q++) {
        std::unordered_set<int64_t> truth(gt.begin() + q * kgt, gt.begin() + q * kgt + 10);
        std::unordered_set<int64_t> found;
        for (int64_t j = 0; j < std::min<int64_t>(10, width); j++) {
            const auto id = ids[q * width + j];
            if (id >= 0 && found.insert(id).second) hits += truth.count(id);
        }
    }
    return double(hits) / (10.0 * nq);
}

// Exact distances for each query's C candidates on the CPU; keeps the 10 closest.
std::vector<int64_t> exact_rerank(const std::vector<float>& base, const std::vector<float>& queries,
                                  int64_t d, const std::vector<int64_t>& cand, int64_t C, int64_t nq) {
    std::vector<int64_t> out(nq * 10, -1);
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t q = 0; q < nq; q++) {
        std::vector<std::pair<float, int64_t>> scored;
        scored.reserve(C);
        const float* qv = &queries[q * d];
        std::unordered_set<int64_t> seen;
        for (int64_t j = 0; j < C; j++) {
            const int64_t id = cand[q * C + j];
            if (id < 0 || id >= static_cast<int64_t>(base.size()) / d || !seen.insert(id).second) continue;
            const float* x = &base[id * d];
            float s = 0;
            for (int64_t t = 0; t < d; t++) s += (qv[t] - x[t]) * (qv[t] - x[t]);
            scored.emplace_back(s, id);
        }
        const size_t keep = std::min<size_t>(10, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end());
        for (size_t j = 0; j < keep; j++) out[q * 10 + j] = scored[j].second;
    }
    return out;
}

// cuVS returns an unordered top-C set. Sort by its estimated distances before
// evaluating the unrefined top 10; this is quality analysis, outside the timer.
std::vector<int64_t> approximate_top10(const std::vector<int64_t>& cand,
                                      const std::vector<float>& estimates, int64_t C, int64_t nq) {
    std::vector<int64_t> out(nq * 10, -1);
    for (int64_t q = 0; q < nq; ++q) {
        std::vector<std::pair<float, int64_t>> scored;
        for (int64_t j = 0; j < C; ++j)
            if (cand[q * C + j] >= 0) scored.emplace_back(estimates[q * C + j], cand[q * C + j]);
        const auto keep = std::min<size_t>(10, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end());
        for (size_t j = 0; j < keep; ++j) out[q * 10 + j] = scored[j].second;
    }
    return out;
}

rq::search_mode parse_mode(const std::string& s) {
    if (s == "quant4") return rq::search_mode::QUANT4;
    if (s == "quant8") return rq::search_mode::QUANT8;
    if (s == "lut16") return rq::search_mode::LUT16;
    if (s == "lut32") return rq::search_mode::LUT32;
    throw std::runtime_error("unknown --mode " + s);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        const std::string base_path = args.required("base"), query_path = args.required("query");
        const std::string gt_path = args.required("gt"), csv_path = args.str("csv");
        const int64_t nlist = args.num("nlist", 1024), batch_arg = args.num("batch", 0);
        const int reps = static_cast<int>(args.num("reps", 5));
        const bool transfer = args.num("transfer", 1) != 0;
        // --e2e-csv: also time candidates + our CPU rerank (cpu_rerank.cpp), batch by batch
        const std::string e2e_path = args.str("e2e-csv");
        const auto bits_list = args.list("bits", "1,2,3,4");
        const auto nprobe_list = args.list("nprobe", "16,32,64");
        const auto c_list = args.list("C", "100,1000");
        const std::string mode_name = args.str("mode", "quant4");
        const bool warmup = args.num("warmup", 0) != 0;  // 1: throwaway index before the baseline (hides ~640 MB of cuVS workspace; ablation only)
        const rq::search_mode mode = parse_mode(mode_name);
        args.reject_unknown();
        if (reps < 1 || nlist < 1 || batch_arg < 0 || bits_list.empty() ||
            nprobe_list.empty() || c_list.empty()) throw std::runtime_error("invalid search parameters");
        for (auto bits : bits_list) if (bits < 1 || bits > 9) throw std::runtime_error("bits must be 1..9");
        for (auto np : nprobe_list) if (np < 1 || np > nlist) throw std::runtime_error("nprobe must be 1..nlist");
        for (auto C : c_list) if (C < 10) throw std::runtime_error("C must be at least 10");

        int64_t n, d, nq, dq, ngt, kgt;
        auto base = load_vectors<float>(base_path, n, d);
        auto queries = load_vectors<float>(query_path, nq, dq);
        auto gt = load_vectors<int32_t>(gt_path, ngt, kgt);
        if (dq != d || ngt < nq || kgt < 10 || nq < 1) throw std::runtime_error("query / ground-truth shapes do not match");
        const int64_t batch = (batch_arg <= 0 || batch_arg > nq) ? nq : batch_arg;
        const std::string cuvs_version = CUVS_VERSION;
        std::printf("cuvs %s, base %lld x %lld, queries %lld, nlist %lld, batch %lld, mode %s\n",
                    cuvs_version.c_str(), (long long)n, (long long)d, (long long)nq, (long long)nlist,
                    (long long)batch, mode_name.c_str());

        CUDA_OK(cudaFree(nullptr));
        raft::device_resources handle;
        auto stream = raft::resource::get_cuda_stream(handle);
        {  // load cuBLAS (handle + one tiny GEMM) before the baseline, as in every benchmark
            cublasHandle_t h = raft::resource::get_cublas_handle(handle);
            float* m = nullptr;
            CUDA_OK(cudaMalloc(&m, 3 * 32 * 32 * sizeof(float)));
            CUDA_OK(cudaMemset(m, 0, 3 * 32 * 32 * sizeof(float)));
            const float one = 1.0f, zero = 0.0f;
            cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &one, m, 32, m + 1024, 32, &zero, m + 2048, 32);
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaFree(m));
        }
        const double context_mb = used_mb();
        std::printf("device memory with the CUDA context, handle and cuBLAS: %.0f MB\n", context_mb);

        FILE* csv = open_csv(csv_path,
                             "algo,nlist,nprobe,C,nq,search_ms,qps,index_mb,build_s,recall10_no_rerank,"
                             "recall10_rerank,batch,gpu_index_mb,gpu_peak_mb,rerank_timed,bits_per_dim,mode,cuvs,"
                             "transfer,warmup,timing_version,memory_version");

        auto queries_d = raft::make_device_matrix<float, int64_t>(handle, nq, d);
        float* queries_pinned = nullptr;  // where each timed search starts when transfer is on
        CUDA_OK(cudaMallocHost(&queries_pinned, nq * d * sizeof(float)));
        std::copy(queries.begin(), queries.end(), queries_pinned);
        if (!transfer) raft::copy(queries_d.data_handle(), queries_pinned, nq * d, stream);
        raft::resource::sync_stream(handle);

        const double query_allocation_mb = used_mb() - context_mb;
        if (warmup) {  // throwaway warm-up on the first 100,000 vectors: cuVS's one-time setup goes into the baseline
            const int64_t wn = std::min<int64_t>(n, 100000), wq = std::min<int64_t>(nq, 128);
            rq::index_params wp;
            wp.n_lists = static_cast<uint32_t>(std::min<int64_t>(nlist, wn / 32));
            wp.bits_per_dim = static_cast<uint32_t>(bits_list[0]);
            auto warm = rq::build(handle, wp, raft::make_host_matrix_view<const float, int64_t>(base.data(), wn, d));
            rq::search_params sp;
            sp.n_probes = 16;
            sp.mode = mode;
            auto wn_d = raft::make_device_matrix<int64_t, int64_t>(handle, wq, 100);
            auto wd_d = raft::make_device_matrix<float, int64_t>(handle, wq, 100);
            raft::copy(queries_d.data_handle(), queries_pinned, wq * d, stream);
            rq::search(handle, sp, warm,
                       raft::make_device_matrix_view<const float, int64_t>(queries_d.data_handle(), wq, d),
                       wn_d.view(), wd_d.view());
            raft::resource::sync_stream(handle);
        }
        CUDA_OK(cudaDeviceSynchronize());
        // Query buffers are resident search memory and must not be subtracted.
        const double base_mb = warmup ? used_mb() - query_allocation_mb : context_mb;
        std::printf("device baseline excluding query buffers: %.0f MB%s\n", base_mb,
                    warmup ? " (warm-up ablation)" : "");

        for (int64_t bits : bits_list) {
            rq::index_params ip;
            ip.n_lists = static_cast<uint32_t>(nlist);
            ip.bits_per_dim = static_cast<uint32_t>(bits);
            const auto t0 = Clock::now();
            // From host memory: no full-precision copy of the dataset stays on the GPU.
            auto index = rq::build(handle, ip,
                                   raft::make_host_matrix_view<const float, int64_t>(base.data(), n, d));
            raft::resource::sync_stream(handle);
            const double build_s = std::chrono::duration<double>(Clock::now() - t0).count();
            const double gpu_index_mb = used_mb() - base_mb;
            const double index_mb = n * d * bits / 8.0 / kMB;
            const std::string algo = "ivf_rabitq_b" + std::to_string(bits);
            std::printf("=== %s: build %.1f s, codes %.0f MB, on GPU %.1f MB\n", algo.c_str(), build_s,
                        index_mb, gpu_index_mb);

            for (int64_t nprobe : nprobe_list) {
                for (int64_t C : c_list) {
                    rq::search_params sp;
                    sp.n_probes = static_cast<uint32_t>(nprobe);
                    sp.mode = mode;
                    std::vector<int64_t> cand(nq * C);
                    std::vector<float> estimates(nq * C);
                    auto nbr_d = raft::make_device_matrix<int64_t, int64_t>(handle, batch, C);
                    auto dist_d = raft::make_device_matrix<float, int64_t>(handle, batch, C);
                    auto search_all = [&] {
                        for (int64_t off = 0; off < nq; off += batch) {
                            const int64_t b = std::min(batch, nq - off);
                            if (transfer)
                                raft::copy(queries_d.data_handle() + off * d, queries_pinned + off * d, b * d, stream);
                            rq::search(handle, sp, index,
                                       raft::make_device_matrix_view<const float, int64_t>(
                                           queries_d.data_handle() + off * d, b, d),
                                       raft::make_device_matrix_view<int64_t, int64_t>(nbr_d.data_handle(), b, C),
                                       raft::make_device_matrix_view<float, int64_t>(dist_d.data_handle(), b, C));
                            raft::copy(cand.data() + off * C, nbr_d.data_handle(), b * C, stream);
                            raft::copy(estimates.data() + off * C, dist_d.data_handle(), b * C, stream);
                            raft::resource::sync_stream(handle);
                        }
                    };
                    search_all();  // warm-up
                    std::vector<double> times;
                    for (int r = 0; r < reps; r++) {
                        const auto s0 = Clock::now();
                        search_all();
                        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - s0).count());
                    }
                    const double ms = median(times);
                    // Index, queries and output buffers are all on the device during the search.
                    const double peak_mb = peak_during(search_all) - base_mb;
                    const double no_rerank = recall_at_10(approximate_top10(cand, estimates, C, nq), 10, gt, kgt, nq);
                    const double reranked = recall_at_10(exact_rerank(base, queries, d, cand, C, nq), 10, gt, kgt, nq);
                    const double qps = nq / (ms / 1e3);
                    std::printf("nprobe=%-3lld C=%-4lld search_ms=%8.1f qps=%9.0f  R@10 no_rerank=%.4f "
                                "rerank=%.4f  peak %.1f MB\n", (long long)nprobe, (long long)C, ms, qps,
                                no_rerank, reranked, peak_mb);
                    if (csv) {
                        std::fprintf(csv, "%s,%lld,%lld,%lld,%lld,%.3f,%.1f,%.1f,%.2f,%.5f,%.5f,%lld,%.1f,%.1f,0,%lld,%s,%s,%d,%d,%s,context_cublas_v2\n",
                                     algo.c_str(), (long long)nlist, (long long)nprobe, (long long)C, (long long)nq,
                                     ms, qps, index_mb, build_s, no_rerank, reranked,
                                     (long long)(batch_arg <= 0 ? 0 : batch), gpu_index_mb, peak_mb,
                                     (long long)bits, mode_name.c_str(), cuvs_version.c_str(), int(transfer), int(warmup),
                                     transfer ? "host_to_host_v2" : "device_query_v2");
                        std::fflush(csv);
                    }
                    if (!e2e_path.empty()) {
                        // Same rerank team as bench_pipeline: all OpenMP threads minus one.
                        const int rerank_threads = std::max(1, omp_get_max_threads() - 1);
                        const int saved_threads = omp_get_max_threads();
                        omp_set_num_threads(rerank_threads);
                        std::vector<int32_t> cand32(batch * C), top(nq * 10);
                        std::vector<float> top_d(nq * 10);
                        auto e2e_all = [&] {
                            for (int64_t off = 0; off < nq; off += batch) {
                                const int64_t b = std::min(batch, nq - off);
                                if (transfer)
                                    raft::copy(queries_d.data_handle() + off * d, queries_pinned + off * d, b * d, stream);
                                rq::search(handle, sp, index,
                                           raft::make_device_matrix_view<const float, int64_t>(
                                               queries_d.data_handle() + off * d, b, d),
                                           raft::make_device_matrix_view<int64_t, int64_t>(nbr_d.data_handle(), b, C),
                                           raft::make_device_matrix_view<float, int64_t>(dist_d.data_handle(), b, C));
                                raft::copy(cand.data() + off * C, nbr_d.data_handle(), b * C, stream);
                                // the same copies as the timed candidate stage (IDs and estimates)
                                raft::copy(estimates.data() + off * C, dist_d.data_handle(), b * C, stream);
                                raft::resource::sync_stream(handle);
                                for (int64_t i = 0; i < b * C; i++) cand32[i] = static_cast<int32_t>(cand[off * C + i]);
                                const RerankArgs ra{base.data(), queries.data() + off * d, cand32.data(), d, b, C, 10, 4};
                                cpu_rerank(ra, top.data() + off * 10, top_d.data() + off * 10);
                            }
                        };
                        e2e_all();  // warm-up
                        std::vector<double> et;
                        for (int r = 0; r < reps; r++) {
                            const auto s0 = Clock::now();
                            e2e_all();
                            et.push_back(std::chrono::duration<double, std::milli>(Clock::now() - s0).count());
                        }
                        const double e2e_ms = median(et);
                        const std::vector<int64_t> top64(top.begin(), top.end());
                        const double e2e_recall = recall_at_10(top64, 10, gt, kgt, nq);
                        std::printf("  end to end (candidates + CPU rerank, per batch): %8.1f ms, qps=%9.0f, R@10=%.4f\n",
                                    e2e_ms, nq / (e2e_ms / 1e3), e2e_recall);
                        FILE* ef = std::fopen(e2e_path.c_str(), "a");
                        if (ef) {
                            std::fseek(ef, 0, SEEK_END);
                            if (std::ftell(ef) == 0)
                                std::fprintf(ef, "library,algo,nlist,nprobe,C,nq,batch,threads,cand_ms,e2e_ms,e2e_qps,recall10,gpu_peak_mb\n");
                            std::fprintf(ef, "cuvs,%s,%lld,%lld,%lld,%lld,%lld,%d,%.3f,%.3f,%.1f,%.5f,%.1f\n", algo.c_str(),
                                         (long long)nlist, (long long)nprobe, (long long)C, (long long)nq,
                                         (long long)(batch_arg <= 0 ? 0 : batch), rerank_threads, ms, e2e_ms,
                                         nq / (e2e_ms / 1e3), e2e_recall, peak_mb);
                            std::fclose(ef);
                        }
                        omp_set_num_threads(saved_threads);
                    }
                }
            }
        }
        if (csv) std::fclose(csv);
        cudaFreeHost(queries_pinned);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
