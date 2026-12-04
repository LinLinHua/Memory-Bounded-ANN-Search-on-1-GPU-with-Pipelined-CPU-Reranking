// C entry point to the CPU rerank (cpu_rerank.cpp), so the Python baselines can rerank their
// candidates with exactly the code our pipeline uses (OpenMP across queries, SIMD distances).
// Same arguments as bench_pipeline: k = 10, prefetch distance 4.
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC src/cpu_rerank.cpp src/cpu_rerank_capi.cpp
//            -o libcpu_rerank.so
#include "cpu_rerank.h"

#include <omp.h>

// Rerank team size; bench_pipeline uses all OpenMP threads minus one (the scan thread) in every mode,
// so the library baselines are run with the same team.
extern "C" void cpu_rerank_set_threads(int threads) { omp_set_num_threads(threads); }

extern "C" void cpu_rerank_c(const float* base, const float* queries, const int32_t* cand, int64_t d,
                             int64_t nq, int64_t C, int k, int prefetch_dist, int32_t* out_ids,
                             float* out_dists) {
    const RerankArgs args{base, queries, cand, d, nq, C, k, prefetch_dist};
    cpu_rerank(args, out_ids, out_dists);
}
