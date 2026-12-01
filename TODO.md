# EE451 Project TODO

Memory-Bounded ANN Search on a Single GPU with Pipelined CPU Reranking

分工：**LL** = Lin Lin（GPU kernel）｜**XJ** = Xinyi（CPU / pipeline）｜**HS** = He Sui（資料 / baseline）

時間沿用分工表的 Day 1–14，開工日再填：Day 1 = ____

> 2026-11-27 稽核更新：按伺服器證據更新，完整記錄見 `docs/hs_audit_20261127.md`。
> 資料完整性、建置／回歸與非流水線正確性檢查已通過；SIFT1M job15006097（12:36）
> 及 DEEP10M job14998177（26:43）均成功，CPU 彙整 job15006098 已成功校驗並發布
> `results/audit_final/` 的 216 行配置（每資料集 108 行）及預算／模型數值產物。
> 各資料集內全部方法使用同一 A40／同 12 CPU；兩資料集雖同在 b11-09，但 GPU UUID 不同。
> SIFT14998176 失敗與彙整14998787 取消的記錄保留；conda PATH 修正及五項真實 import gate
> 有獨立證據。伺服器因缺少 Matplotlib 明確跳過繪圖；本機三組 PNG/PDF 已通過最終視覺 QA，
> Google 報告已同步兩個資料集的核驗表格、模型限制與負面結果，讀回內容已核對。
> 原提案的 pipeline、延遲／擴展實驗及獨立 Faiss binary index 不因此變成已完成。

## Day 1–3：環境與 baseline

- [x] **全員** 確認 CARC 帳號和共用目錄（資料不要放 home）
- [x] **全員** 建立共用 Git repo

### XJ

- [x] 在登入節點確認可用的 GCC、CUDA module，寫好環境設定腳本
- [x] 寫 `.fvecs` / `.ivecs` 讀取
- [x] 寫串行 brute force，用 CPU 節點測試：前 100 個查詢在 SIFT1M 上 Recall@10 應為 1.0（距離相同的情況除外）
- [x] 用 CPU 節點跑完 SIFT1M 10,000 個查詢，確認程式正確
- [x] 提交一個短 sbatch 到 A40 節點，一次記錄 CPU 型號、實體核心數、NUMA、AVX2/AVX-512、GPU 拓撲，並跑 STREAM
- [x] 在 A40 節點上重跑串行 baseline，作為正式的加速比參考

### LL

- [x] 寫 GPU brute force（cuBLAS GEMM + top-k），結果要和串行版一致
- [x] 產生 DEEP10M ground truth
- [x] 實測 GPU 記憶體頻寬和 PCIe 頻寬

### HS

- [x] 下載 SIFT1M、DEEP10M，轉成統一格式；資料大小、維度、有限值與 manifest 校驗已驗證（job 14992456）
- [x] 安裝 Faiss、cuVS：兩個 conda 環境已實測，版本與重現入口已記錄
- [x] SQ8、SQ4、自研 1-bit 與 cuVS IVF-RaBitQ 的可行性已有結果，召回率按精排後計算
- [ ] 最初計畫的獨立 Faiss binary index 實驗未加入最終 runner；若保留這項承諾需補做，不能與 IVF-RaBitQ 混稱

### Day 3 全員檢查點

- [x] 定好資料、候選 ID、結果三個格式，已寫進 `docs/interfaces.md`
  - 候選 ID 是原始向量 ID，不是重排後的位置
  - 候選不足 C 個時的填充值
  - 結果按距離由小到大排列
- [x] 確認資料目錄和 CSV 結果欄位；計時、顯存與單位定義見 `docs/measurement.md`

## Day 4–7：端到端跑通

### LL

- [x] 寫 k-means，建立 IVF（SIFT1M L = 1,024；DEEP10M L = 4,096）
- [x] 寫 8-bit 掃描 kernel
- [x] 寫 1-bit 掃描 kernel（隨機旋轉 + residual sign + XOR/popcount）
- [x] 用 CUB 完成第一版 top-C

### XJ

- [x] 寫 OpenMP + SIMD CPU 精排，先用假候選測試，結果要和 brute force 一致
- [x] 加 prefetch，可用參數開關
- [x] 寫 GPU zero-copy 精排（pinned host memory）
- [x] 寫預算 allocator：僅對經過自研 scanner allocator 的配置強制 B；CUDA runtime、驗證緩衝區及隱藏 library 配置不在該計數器內，另以測量政策記錄
- [x] 用 `cudaMemGetInfo` 記錄基準值和搜尋峰值

### HS

- [x] 寫正確性檢查腳本並完成修正後驗證（job 14993169）
  - FP32 距離使用明確的混合容差 `abs(error) <= 1e-6 + 1e-4*abs(float64_ref)`；
    原本純相對容差無法正確處理零距離附近的消去誤差，修改原因與誤差均已記錄
  - GPU brute force 要和串行版、Faiss `IndexFlatL2`、SIFT1M 官方答案一致
  - 掃描距離要和 CPU 解碼結果一致
  - top-C 要和 CPU partial sort 一致
- [x] 寫 Faiss、cuVS 掃參數腳本，修正不支援的參數、候選排序、傳輸計時與 query-buffer 顯存計數
  - Faiss temporary pool 關閉；其他 library 駐留工作區計入採樣峰值，不能假設刪除 index 就釋放全部資源
  - 新 cuVS/RaBitQ 網格使用逐配置獨立程序，避免前一配置的工作區污染顯存結果

### Day 7 全員檢查點（最重要）

- [x] SIFT1M 端到端跑通：GPU 掃描 → 候選 ID → CPU 精排 → Recall
- [x] 非流水線正確性檢查全部通過：全量 GT 比較、48 組組件檢查與代表性 budget allocator 檢查（job 14993169）
- [x] CPU/GPU 精排的鄰居集合一致，允許真實邊界距離並列；ID、距離、候選歸屬及 padding 均驗證

非流水線檢查已通過。pipeline 與 sequential 的一致性由 XJ 的競爭檢查另行驗證（見下）。

## Day 8–10：完整功能與主要實驗

### LL

- [x] 寫 4-bit 掃描 kernel
- [x] 用 Nsight Compute 量掃描頻寬，計算占 696 GB/s 的比例

### XJ

- [x] 寫 sequential 版和 pipeline 版（CUDA streams + 深度 1 的佇列） — `bench_pipeline`（job 14870665）；用 scan 執行緒而非多個 stream
- [x] 確認 pipeline 和 sequential 回傳的結果完全相同 — 改為競爭檢查（scan 同分時本身不確定）
- [x] 完成精排時間拆解（結果 3）：C 從 10 到 1,000 — `bench_rerank_breakdown`（job 14870665）
  - 候選 ID 傳輸
  - 讀取向量或 PCIe 傳輸
  - 距離計算
  - 結果回傳

### HS

- [x] 完成預算分析工具：以同 batch 的實測 `gpu_peak_mb` 篩選 1/16、1/8、1/4、1/2 預算，回歸測試通過
- [x] SIFT15006097／DEEP14998177／彙整15006098 全部成功；最終預算表已生成，無可行「已測配置」不等於全域不可行
- [x] Faiss、cuVS 基線與參數掃描已有歷史結果；缺陷已修正並保留記錄
- [x] 完成新 SQ/PQ/Flat/RaBitQ 全網格並按 0.90/0.95/0.99 目標重新比較，保留實際 recall；每個資料集內同 node／GPU／12 CPU，跨資料集的 GPU UUID 分別記錄
- [x] 修正頻寬模型與分析工具：分離實測、stage-sum 與 ideal-overlap 估算，避免冒稱 pipeline 實測
- [x] 新最終網格的模型對照、預算最優配置與數值摘要已生成；結論按有限網格解讀，pipeline 仍是估算

## Day 11–12：分析與重現

### LL

- [x] 用 Nsight 分析和 cuVS 的差距
- [x] 優化 top-C

### XJ

- [x] 量 batch 1、16 的 P50、P99 latency
- [x] 量 OpenMP scaling：1 個執行緒到全部核心 — 只到 16 核（debug 節點共用），數字有雜訊
- [x] 比較 pipeline 和 sequential 的 QPS，對照加速公式（結果 4）
- [x] 計算相對串行 baseline 的端到端加速（結果 5） — `scripts/xj_summary.py`；DEEP10M 串行版改為可讀 .fbin

### HS

- [x] 完成 `scripts/reproduce_hs_audit.sh` 與彙整入口；失敗碼、fresh output、module 初始化和 CPU12 scope 回歸均通過
- [x] 修正實際 SIFT作業暴露的巢狀 conda PATH 問題：固定目標環境 `bin`、`hash -r` 和 `sys.prefix` 驗證；五項巢狀 import gate 通過
- [x] 新統一效能重跑與相依彙整實際通過：15006097／14998177／15006098，完整 216 行經 curator 驗證
- [x] 已由完整最終網格生成三組 PNG/PDF 與輸入 CSV，圖例／標籤修正後通過視覺 QA，並完成 Google 報告整合；伺服器的 PLOTS SKIPPED 歷史記錄保留

## Day 13–14：報告與提交

- [x] **LL** 寫 kernel 和分析章節
- [x] **XJ** 寫 pipeline 和精排章節 — `docs/xj_pipeline_and_rerank.md`，含預算下的 pipeline（job 14870691）
- [x] **HS** README、稽核與最終數值記錄已更新，三組圖視覺 QA 與 Google 報告同步完成；保留有限網格／估算限制（pipeline 由 XJ 另行完成，不在稽核範圍）
- [ ] **全員** 按 README 從頭跑一次，確認其他人也能重現
- [ ] **全員** 核對每張圖都能由腳本產生，並記錄負面結果（例如沒有 crossover、輸給 cuVS）
- [ ] **全員** 準備 presentation

## 必交結果

- [x] 結果 1（本次核驗範圍）：1/4/8-bit 精排後 Recall@10–候選 QPS、預算與 Faiss/cuVS／模型對照圖已核驗；無精排召回欄位已修正並保留於 CSV，圖與報告不冒稱端到端 QPS
- [x] 結果 2：最終配置的預算 B 與採樣增量顯存峰值已輸出；代表性自研 allocator 接受／拒絕另驗證，不冒稱全程／全部隱藏配置硬上限證明
- [ ] 結果 3：CPU 與 GPU 精排的時間拆解
- [ ] 結果 4：pipeline 與 sequential 的 QPS，以及 batch 1、16 的 P50、P99 latency
- [ ] 結果 5：掃描頻寬比例、OpenMP scaling、相對串行 baseline 的加速

## Optional（必交完成後才做）

- [ ] GIST1M
- [ ] Dynamic batching
- [ ] KV-cache retrieval
- [ ] Binary tensor-core 掃描

## 實驗前必查

- [x] 在計算節點上編譯，尤其不跨節點複用 `-march=native` binary
- [x] 新 runner 記錄來源 hash、資料集、參數、node、GPU UUID、job ID、CPU／OpenMP 與環境版本
- [x] GPU 計時等待實際完成；Faiss host-return、cuVS sync 與自研 streams 同步規則已檢查
- [x] 設定 `OMP_PLACES=cores`、`OMP_PROC_BIND=close` 與同 job CPU 數；完整 NUMA／跨執行緒擴展研究仍屬 XJ 待辦
- [x] 新正式 GPU candidate-stage runner warm-up 後跑五次取中位數；CPU stage 的既有三次量測會另外註明
- [x] 正式 candidate-stage 網格固定 A40；每個資料集各方法在同一 job／GPU／CPU 配額中依序跑，記錄 GPU 可見性與 UUID
