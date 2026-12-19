# uStrata gfx1034 Uplift Status

- **Phase 0 (Baseline & Environment Audit):** DONE. Fresh `./build.sh q4lite` baseline on `turing` (RX 6400, i7-4790, 16 GB RAM, ROCm 10.2, PCIe 3.0 x4 3.192 GB/s H2D): `short_128` 96.6 PP / 19.4 TG, `R0_4k` 261.5 PP / 28.3 TG, `R1_4k` 241.2 PP / 25.5 TG, `R2_4k` 213.6 PP / 25.5 TG, 0 dmesg faults. Discovered `gfx1034-rocblas-5.8.0.txt` had 12 duplicate keys disabling rocBLAS tuning.
- **Branch `exp/rocblas-dedup` (`1ac25f7`):** PASS (ready to merge). Deduplicating 12 keys enables rocBLAS tuning (205 rows, 174 solutions): 4k PP +15.9%..+19.5% (`R0 312.5`, `R1 285.2`, `R2 247.5 tok/s`), `short_128` +19.2% (`115.1 tok/s`), 0 dmesg faults.
- **Phase 1 (`exp/layer-major-prefill`):** DONE — PASS (opt-in `STRATA_LM_BORROW=1` + `STRATA_PREFILL_LAYER_MAJOR=1` + `STRATA_LM_HIP=1`).
  - Alone vs `main`: `R0_4k` +10.8% (`289.8`), `R1_4k` +13.3% (`273.3`), `R2_4k` **+21.8%** (`260.2`), 100% exact 64/64 tokens on R0/R1/R2, 94.8 MiB free VRAM, 0 dmesg faults.
  - Combined with `exp/rocblas-dedup`: `R0_4k` **326.7** (+24.9%), `R1_4k` **311.9** (+29.3%), `R2_4k` **304.4** (+42.5%), `R1_8192` **343.8 tok/s** (+21.3% over CM 283.4, 8.58 GB streamed in 1 super-chunk).
  - Gated at `>=3072` tokens so 512/1024/2048 stay on chunk-major with zero regression.
- **Phase 2 (CPU expert pool):** IN PROGRESS.
