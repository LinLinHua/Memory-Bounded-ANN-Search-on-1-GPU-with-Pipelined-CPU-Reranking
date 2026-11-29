# XJ report text, draft (paste into the Google Doc)

Status: A, C, D and E use final data. B (pipeline speedup, latency) and the end-to-end speedup wait for
job 15081459, which measures the pipeline, the bulk baseline and the serial baseline in one run.
Figures: `docs/figures/xj_rerank_cpu_gpu.png` (Fig. A), `docs/figures/xj_budget_qps.png` (Fig. C).
Regenerate with `python3 scripts/xj_figures.py`.

---

## 1. Parallelization Strategy: append after "The CPU rerank runs with OpenMP threads, SIMD distances and prefetching."

To overlap the two stages, a host thread runs the GPU scan of batch b+1 while the OpenMP team reranks
batch b. Two candidate buffers form a queue of depth one, and the scan thread waits on the GPU with
blocking synchronization, so it does not take a core from the rerank.

## 2. Experimental Setup: append to "How we measure"

The end-to-end pipeline uses 16 cores (15 rerank threads and the scan thread) and times the same region
plus the rerank, from queries in host memory to the final top 10 in host memory.

## 3. Result and Analysis: "CPU rerank and pipeline" (replaces the current "CPU rerank" paragraph and the TODO)

> Note for the team: the current paragraph (Lin Lin's) gives ideal overlap estimates of 1.049× and
> 1.375× from rerank times of another run. Its replacement waits for the decision on which run the CPU
> times come from (job 15081459 measures all of them together).

**Where to rerank (A).** Reranking on the CPU is faster than on the GPU for C ≥ 50 (Fig. A). At
C = 1,000 on DEEP10M the CPU needs 134 ms for 10,000 queries, while the GPU needs 230 ms, 99% of it
reading the full vectors from host memory over PCIe. Those reads are scattered 384-byte vectors and reach
only 17 GB/s, against 37 GB/s for the CPU gathering from its own memory. Sending the candidate IDs to the
CPU costs 1.5 ms. Only for C ≤ 20 is the GPU faster, by under 1 ms.

*Fig. A. Rerank time against the number of candidates C, DEEP10M, 1-bit candidates, 10,000 queries.*

**Pipeline throughput (B).** [Pending job 15081459: table of bulk sequential vs pipelined QPS at batch 128
for 1-bit C=1000 and 4-bit C=100 on both datasets, measured vs ideal speedup, and Fig. B over batch
sizes. One sentence: batch 10,000 gives no gain, because a single batch leaves nothing to overlap.]

**Correctness (C).** One extra pipelined run keeps the candidates it reranked; reranking them again
afterwards gives bit-identical results in every setting, so the pipeline has no races. Sequential and
pipelined results differ in 0.05–1.3% of entries with the same recall, because ties at the C-th place
are kept in the order of atomic updates.

**Latency.** [Pending job 15081459. One sentence: the pipeline raises throughput but not per-batch
latency.]

**Under a GPU memory budget (D).** We set software budgets of 1/16 to 1/2 of the FP32 data and count a
setting as fitting only if the measured peak GPU memory is within the budget (Fig. C). On DEEP10M,
nothing fits at 1/16 (228 MiB). At 1/8 (457 MiB) only the 1-bit index fits, and it still reaches
46.2K queries/s (peak 382 MiB), 6% below the best setting at any budget (48.9K, 4-bit). From 1/4 up,
1-bit and 4-bit codes are within 2% of each other; 8-bit codes reach half the throughput, as the scan
reads twice the bytes. Recall@10 stays at 0.984–0.986 throughout.

*Fig. C. Best pipelined throughput that fits each GPU memory budget, DEEP10M. 4-bit and 8-bit codes do
not fit at 1/8 and below; nothing fits at 1/16.*

**CPU scaling (E).** The rerank is memory-bound: at C = 1,000 on DEEP10M it speeds up 6.2× on 8 threads
and no further on 16, at about 28 GB/s of random reads. CPU timings vary up to 2× between runs because
the node is shared with other jobs.

**End-to-end.** [Pending job 15081459: speedup of the pipelined search over the serial exact search,
same run.]

## 4. Small edits elsewhere

| Where | Replace | With |
|---|---|---|
| Fig. 1 caption | "Batch overlap is proposed and has not yet been integrated or measured." | "Batch overlap is measured in Section [Result and Analysis]." |
| Correctness, last sentence | "Integrated pipeline correctness remains unvalidated." | "A race check on the integrated pipeline gives bit-identical results in every setting." |
| Conclusion, last sentence | "Integrated pipeline throughput, latency and CPU-thread scaling still require measurement." | [Pending job 15081459: one sentence on pipeline throughput.] "Under a GPU budget of 1/8 of the FP32 data, only 1-bit codes fit and still reach 94% of the best throughput." |
| Team Contributions, Xinyi Jie | "data loaders, serial reference, CPU rerank, GPU memory budget, and pipeline development (integration and end-to-end validation pending)." | "data loaders, serial reference, CPU rerank and its CPU/GPU comparison, the CPU–GPU pipeline and its validation, and the GPU memory budget experiments." |
