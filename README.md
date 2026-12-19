# ministrata-1034

Local LLM serving tuned for a **4 GB RDNA2 laptop GPU** (Radeon RX 6500M, `gfx1034`) with 14-16 GB of system RAM.
Mixture-of-experts models whose weights don't fit in VRAM stream their experts from RAM; the engines are
[PolyStrata / Strata](docs/POLYSTRATA-README.md) with gfx1034-specific kernels and tuning on top.

One command starts an OpenAI-compatible server (`/v1/chat/completions`, tool calls, streaming) for one of these:


| Profile | Model | Quantization | Context | Prefill (tok/s) | Decode (tok/s) |
|:--|:--|:--:|--:|--:|--:|
| `qwen4` | Qwen4 35B-A3B · Thinking · MTP | IQ2_S | 32k | ~240 | 32–40 |
| `qwen4-nothink` | Qwen4 35B-A3B · No Thinking · MTP | IQ2_S | 32k | ~240 | 32–40 |
| `qwen4-64k` | Qwen4 35B-A3B · No Drafter | IQ2_S | 64k | 237 | 24* |
| `mellum-instruct` | Mellum 2.1 12B-A2.5B · Instruct-MTP | IQ3_M | 64k | 591 / 477 | 56 / 48 |
| `mellum-think` | Mellum 2.1 12B-A2.5B · Thinking-MTP | Q3_K_M | 64k | 587 / 472 | 55 / 51 |
| `minicpm5` | MiniCPM5 15B-A2.5B · Thinking | IQ3_M | 64k | 515 / 333 | 39 / 32 |
| `minicpm5-nothink` | MiniCPM5 15B-A2.5B · No Thinking | IQ3_M | 64k | 515 / 333 | 39 / 32 |

Quality checks (40 HumanEval / 60 GSM8K / 16 tool-call prompts) are in `tune/results/`; every default
here passed them before it became a default.

## Install

Needs: Linux, ROCm (HIP + rocBLAS; tested with ROCm 10.3 / rocBLAS 5.9.0), python3 with venv, curl, cmake + ninja
(or let the venv install them), your user in the `render` and `video` groups, ~60 GB of disk for all models.

```bash
git clone <this repo> ministrata-1034 && cd ministrata-1034
./install.sh                          # venv + both engines + all models (~54 GB)
./install.sh --models mellum,minicpm5 # or just some (mellum-instruct, mellum-think, minicpm5, qwen4)
```

`install.sh` is safe to re-run: downloads resume and are checked (sha256 / size), builds are incremental.
It also rewrites the run configs (`terminal/strata-*.json`) to point at wherever you cloned the repo.

## Run

```bash
ministrata                      # pick from a menu
ministrata qwen4                # or by name (ministrata --list)
ministrata mellum --port 8081   # other port; --host 127.0.0.1 to keep it local
ministrata -n minicpm5          # dry run: show the command
```

One model at a time (4 GB card). All per-model settings - context, KV format, kernel switches, VRAM reserve,
drafter - live in `terminal/strata-<name>.json`; `ministrata` only picks one.

## What was changed for gfx1034

- **sdot4 for gfx1033-1036** (`engine/include/strata/hip_compat/intrinsics.hpp`): dp4a fell back to a byte loop on
  gfx1034. Bit-exact; dense mmvq 1.6-2.3x, decode +18-32 % on every model.
- **FP16 prompt GEMMs on gfx1034** (`arch_defaults.hpp`): Qwen4 prefill +25-30 %.
- **rocBLAS solution table** (`terminal/tools/hip/gfx1034-rocblas-*.txt`, via `STRATA_ROCBLAS_TUNING`): prefill +12-37 %.
- **Fused flash-attention prefill** (`engine/src/poly/hip_fa_prefill.cuh`) and split-K decode attention, templated for
  head dim 128 and GQA group 8/16: Mellum 61k prefill 190 -> 445 tok/s.
- **Qwen4 MTP drafter** built from the GGUF's own `blk.40` (`terminal/tools/mtp_rt_gguf.py`): decode 28 -> 40 tok/s.
- Few-row prompt experts on the quantized kernels (`STRATA_PF_FEWROWS`, kFewRows 24): Qwen4 prefill +16 %.
- Ports: MiniCPM5 (`minicpm5_moe` on the Laguna engine, tool-call dialect), Qwen4 GSQ-RCO fused-tensor GGUFs.

Tuning notes and every measurement: `tune/pending-defaults.md`, `docs/PORT-NOTES.md`.

## rocBLAS tuning table

The table is only valid for the rocBLAS build it was made with (its name carries the version). On another rocBLAS the
engine ignores it - everything still works, prompt processing is ~12-37 % slower. To regenerate it, build
`tune_rocblas` (`cmake --build terminal/build-q4lite --target tune_rocblas`) and see `engine/src/prefill/rocblas_tuning.hpp`.

## Models

Downloaded by `install.sh` from Hugging Face (`models.manifest.json`):
- Qwen4: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ2_S + n-gram table)
- Mellum Thinking: `mradermacher/Mellum2.1-12B-A2.5B-Thinking-MTP-GGUF` (Q3_K_M)
- Mellum Instruct IQ3_M and MiniCPM5 IQ3_M: made for this project, `jerrimu/Mellum2.1-Instruct-IQ3`,
  `jerrimu/MiniCPM5-15B-A2.5B-IQ3`

Each model keeps its own license (Apache-2.0 for Mellum and MiniCPM5; see the Qwen4 repo for Qwen4).

## Credits

Engine: [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) -
their README is kept in `docs/POLYSTRATA-README.md`. Third-party code under `engine/third_party/` keeps its own licenses.

---

## Headless Desktop RX 6400 (`gfx1034`, PCIe 3.0 x4) — Linux `/dev/kfd` Benchmarks

Controlled A/B benchmark suite on a headless Arch Linux (`7.3.9-arch1-1`, ROCm `10.2.0` / rocBLAS `5.8.0`, `/dev/kfd`) host with an **AMD Radeon RX 6400** (4 GB VRAM, 12 CUs, PCIe 3.0 x4 ~3.2 GB/s), **Intel Core i7-4790** (4C/8T), and **16 GB RAM** running `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` (9.39 GiB expert arena, 128k context, `q4_0` KV-resident 20,480, MTP `--spec 2`).

**Protocol:** Deterministic 128-token (`short`) and 4,096-token (`long`) prompts -> 128 generated tokens, `--prompt-cache 0`, 1 warmup + 3 timed runs per A/B config (5 timed runs for Combined Optimal).

| Config | Short TTFT (ms) | Long PP (tok/s) | Short / Long TG (tok/s) | Peak VRAM (Free) | Notes |
|---|---:|---:|---:|---:|---|
| **Linux Baseline** (`ec=212`, `prefill=512`, 5 GiB pin, `MK=0`, `OV=0`) | 1689.9 | 168.6 | 19.3 / 18.0 | 3876 MiB (204) | Windows-equivalent settings; 213 slots, 28.4% / 29.2% hit |
| **Exp 1A: `--expert-cache auto --vram-reserve-mib 256`** | 1786.1 | 169.1 | 21.0 / 21.2 | 3916 MiB (165) | **675 slots (0.62 GiB)** via slot-borrowing; +17.8% long TG |
| **Exp 1B: `--kv-resident 49152`** (`ec=212`) | 1727.5 | — | 16.8 / — | 3873 MiB (207) | 2.4× Windows resident KV without OOM (trades down cache to 41 slots) |
| **Exp 2: 100% Pinned Experts** (9.39 GiB KFD DMA) | **1560.6** | 175.1 | 19.0 / 19.1 | 3875 MiB (205) | Full `cudaHostRegister PORTABLE`; -7.7% TTFT, +3.9% PP, +6.1% long TG |
| **Exp 3: `STRATA_MEGAKERNEL=1`** (all 12 CUs) | 1697.6 | 168.3 | 20.0 / 18.4 | 3877 MiB (203) | Zero stalls; +3.6% / +2.2% decode (reverses WDDM -4..6% regression) |
| **Exp 4A: `STRATA_ADAPT_OVERLAP=1`** | 1692.8 | 168.2 | 18.8 / 19.1 | 3877 MiB (203) | 100% stable on `/dev/kfd` (faulted on WDDM); +6.1% long TG |
| **Exp 5: Combined Optimal (`--prefill 512`, 5-run median)** | 1658.2 | 175.6 | **22.7 / 22.2** | 3912 MiB (168) | **+17.6% / +23.3% decode**, 0 `dmesg` faults, 54.0% / 52.7% hit |
| **Exp 6: Combined Optimal + `--prefill auto`** | — | **228.2** | — / 20.1 | 3914 MiB (166) | Unlocks small-card prompt path; **+35.4% PP** (4k TTFT `23.4 s -> 18.0 s`) |
| **Exp 7: +`res160` + Qwen4 rocBLAS (221 rows) + `--pcie-frac 0.35`** | 1664.3 | **228.5** | **22.4 / 22.6** | 3988 MiB (92) | **788 slots (0.73 GiB)**, 58.1% hit, **+35.5% PP / +25.6% long TG**; 0 `dmesg` faults |
| **Live HTTP + On-Demand CPU Vision (`--vision`)** | — | **196.2** | — / 20.7 | 3914 MiB (166) | 4,259-tok HTTP prompt; 64×64 PNG vision query answered in `5.58 s` (0 MiB VRAM) |

### RX 6400 Progression: Baseline to Optimized

```mermaid
xychart-beta
    title "Qwen4-35B-A3B Prefill Throughput (tok/s)"
    x-axis ["llama.cpp", "Linux Base", "VRAM Cache", "Full Pin", "Optimal p512", "Optimal Auto"]
    y-axis "Prefill (tok/s)" 0 --> 250
    bar [58.4, 168.6, 169.1, 175.1, 175.6, 228.2]
```

```mermaid
xychart-beta
    title "Qwen4-35B-A3B Decode Throughput (tok/s)"
    x-axis ["llama.cpp", "Base Long", "Base Short", "Full Pin", "VRAM Cache", "Optimal Long", "Optimal Short"]
    y-axis "Decode (tok/s)" 0 --> 26
    bar [9.0, 18.0, 19.3, 19.1, 21.2, 22.2, 22.7]
```

## Changes Since Fork

- **Linux `/dev/kfd` Optimal Profile (`terminal/strata-qwen4-linux-optimal.json`):** Tuned Qwen4 35B-A3B config with 128k `q4_0` KV-resident (`20480`), `--prefill auto`, `--expert-cache auto --vram-reserve-mib 256` (676 slots), full 9.39 GiB expert pinning (`STRATA_PARTIAL_PIN_GIB=10.0`), `STRATA_MEGAKERNEL=1`, `STRATA_ADAPT_OVERLAP=1`, and on-demand CPU vision (`strata-vision`, `mmproj-F16.gguf`, `gpu: false`, `idle_s: 120`, zero VRAM overhead).
- **ROCm 10.2.0 / rocBLAS 5.8.0 Tuning Tables (`terminal/tools/hip/gfx1034-rocblas-5.8.0*.txt`):** Added `gfx1034` solution tables for rocBLAS 5.8.0 (112 rows, 92 solutions).
- **Deterministic Benchmark Suite (`terminal/bench_deterministic.py`):** Added routing-entropy-controlled benchmark script across R0/R1/R2 regimes.
- **Host OS Tuning (Arch Linux `/dev/kfd`):**
  - Kernel cmdline: `mitigations=off pcie_aspm=off amdgpu.ppfeaturemask=0xffffffff amdgpu.gttsize=12288 ttm.pages_limit=3145728 ttm.page_pool_size=3145728 transparent_hugepage=madvise nowatchdog intel_idle.max_cstate=2`
  - Unlimited `memlock` (`/etc/security/limits.d/99-inference-memlock.conf` + systemd `DefaultLimitMEMLOCK=infinity`), `zram0` (4 GiB, `pri=100`) + `/swapfile` (8 GiB, `pri=10`), `noatime,commit=60` ext4 mount flags, `/etc/sysctl.d/99-inference.conf`, CPU `performance` + GPU DPM `high`, and persistent `systemd --user` service (`ministrata.service`) with `tty1` autologin + linger.

### Comparison vs. `llama.cpp` Baseline

Compared against historical local `llama.cpp` (`Qwen4-35B-A3B` IQ2_XXS, Ryzen 5 PRO 4650U / Renoir) baselines:
- **Best `llama.cpp` PP:** `58.42 tok/s` (2-run median `56.53 tok/s` on 2,048 fresh tokens, `6.12 tok/s` TG; `-ngl 0 -c 65536 -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 512 -t 8 -tb 8 --spec-type none`)
- **Best `llama.cpp` TG:** `8.95 tok/s` (`8.16–8.64 tok/s` with MTP1 vs. `6.02–6.18 tok/s` without MTP; `-t 4 -tb 8 --spec-type draft-mtp --spec-draft-n-max 1`)
- **Overall `llama.cpp` median (83 eligible runs):** `40.31 tok/s` PP / `6.59 tok/s` TG; no completed vision/media throughput result.
- **`ministrata-1034` Linux `/dev/kfd` RX 6400 speedup:** **~3.9× peak PP** (`228.2` vs. `58.42 tok/s`; **5.7×** vs. median), **~2.5× peak TG** (`22.7` vs. `8.95 tok/s`; **3.4×** vs. median), plus working on-demand CPU vision (`5.58 s` end-to-end, `0 MiB` VRAM).
