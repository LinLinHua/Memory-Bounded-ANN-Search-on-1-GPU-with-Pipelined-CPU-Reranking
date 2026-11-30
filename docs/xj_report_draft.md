# XJ report text (as suggested in the Google Doc)

Status: every XJ paragraph and table is in the Google Doc as a suggestion, from job 15082652
(Nov 29, 2026; breakdown, scaling and pipeline in one run) and the budget jobs 15009265/15009266.
The serial baseline comes from a separate run (Nov 28). Data: `docs/xj_pipeline_and_rerank.md`.
Figures: `docs/figures/xj_rerank_cpu_gpu.png` (Fig. 7), `docs/figures/xj_budget_qps.png` (Fig. 8).

Open for the team: Lin Lin's "CPU rerank" paragraph still gives the old ideal-overlap estimates
(1.049× and 1.375×) and says the pipeline speedup is unmeasured.

---

## Result and Analysis

**Where to rerank.** On DEEP10M, reranking on the CPU is faster than on the GPU for C ≥ 50 (Fig. 7,
Table 4). At C = 1,000 the CPU needs 120 ms for 10,000 queries and the GPU 229 ms, 99% of which is
spent reading the full vectors from host memory over PCIe. These are scattered 384-byte reads, which
reach only 17 GB/s, while the CPU gathers from its own memory at 42 GB/s; sending the candidate IDs to
the CPU costs 1.5 ms. Only for C ≤ 20 is the GPU faster, by under 1 ms. SIFT1M is less clear: the CPU
is faster for C = 100 to 500, but the GPU is faster at C = 50 and at C = 1,000 (212 against 243 ms).

*Fig. 7. Rerank time against the number of candidates C, DEEP10M, 1-bit candidates, 10,000 queries.*

*Table 4. Rerank time in ms for 10,000 queries with 1-bit candidates (C 10–1,000, both datasets).*

**Pipeline throughput.** The gain from overlapping is bounded by (scan + rerank) / max(scan, rerank),
so it is large only when the two stages take similar time (Table 5). The scan time depends on the code
width, while the rerank time depends on C. At C = 100 the rerank takes 20–27 ms against 89–439 ms of
scan, and the pipeline changes throughput by −2% to +13%. At C = 1,000 the rerank takes 117–229 ms,
and the pipeline is 1.21–1.57× faster, 3–7% below the ideal. Batch sizes from 64 to 1,024 change the
speedup little, except SIFT1M 4-bit at batch 64 (1.77×); a single batch of 10,000 queries gives no
gain, as there is nothing to overlap (Table 6). The pipeline raises throughput but does not shorten
each batch: at batch 128 the median latency of a batch is 1.6–7.7 ms pipelined against 1.4–8.4 ms
when each batch is scanned and reranked in turn, while the sequential run that scans all batches first
returns nothing until the end (116–596 ms).

*Table 5. Pipeline throughput at batch 128 (12 settings). Table 6. Speedup against batch size,
C = 1,000.*

**Pipeline correctness.** One extra pipelined run keeps the candidates it reranked; reranking them
again afterwards gives bit-identical results in every setting, so the pipeline has no races.
Sequential and pipelined results differ in 0.05–1.3% of entries with the same recall, because the scan
keeps ties at the C-th place in the order of atomic updates. (Table 7.)

**Under a GPU memory budget.** We set software budgets of 1/16 to 1/2 of the FP32 data and count a
setting as fitting only if its measured peak GPU memory is also within the budget (Fig. 8). On DEEP10M
nothing fits at 1/16 (228 MiB). At 1/8 (457 MiB) only the 1-bit index fits, and it still reaches
46.2K queries/s at a 382 MiB peak, 6% below the best setting at any budget (48.9K, 4-bit). From 1/4
up, 1-bit and 4-bit codes are within 2% of each other; 8-bit codes reach half the throughput because
the scan reads twice the bytes. Recall@10 stays at 0.984–0.986. (Table 8.)

**CPU scaling.** The rerank is memory-bound (Table 9). On DEEP10M at C = 1,000 it runs 6.2× faster on
8 threads than on one and only 6.9× faster on 16, at about 33 GB/s of random reads; at C = 100 it
reaches 6.7–7.0× on 16 threads. On SIFT1M the speedup stays at 4.8–4.9× on 16 threads for C = 100,
and at C = 1,000 it falls from 5.8× on 8 threads to 3.3× on 16. CPU timings vary up to 2× between runs
because the node is shared with other jobs.

*Table 9 caption, end to end: the best pipelined setting (4-bit, C = 100, batch 1,024) reaches
48.5 kQPS on DEEP10M and 76.9 kQPS on SIFT1M, against 6.4 and 49.7 queries/s for the serial exact
search, which was measured in a separate run.*

## Small edits elsewhere (also suggested)

| Where | Replace | With |
|---|---|---|
| Fig. 1 caption | "Batch overlap is proposed and has not yet been integrated or measured." | "Batch overlap is measured in Section Result and Analysis." |
| Correctness, last sentence | "Integrated pipeline correctness remains unvalidated." | "A race check on the integrated pipeline gives bit-identical results in every setting." |
| Conclusion, last sentence | "Integrated pipeline throughput, latency and CPU-thread scaling still require measurement." | "Overlapping the GPU scan with the CPU rerank raises throughput by up to 1.57× when the two stages take similar time (C = 1,000), and under a GPU budget of 1/8 of the FP32 data only 1-bit codes fit and still reach 94% of the best throughput on DEEP10M." |
| Team Contributions, Xinyi Jie | "data loaders, serial reference, CPU rerank, GPU memory budget, and pipeline development (integration and end-to-end validation pending)." | "data loaders, serial reference, CPU rerank and its CPU/GPU comparison, the CPU–GPU pipeline and its validation, and the GPU memory budget experiments." |
