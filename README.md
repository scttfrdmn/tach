# tach

`tach` wraps a command and records GPU utilization and efficiency over time through NVIDIA DCGM. It answers the right-sizing questions for one run: is the GPU busy, are the tensor cores used, is FP64 on the critical path, is the job memory-bound, and how much of the GPU's memory it needs. With a unit of work and an instance price it also reports time, energy and cost per unit, and `tach report` puts several runs side by side.

```
tach -- python train.py
tach --profile hpc --label g6e-gromacs --work 12.5 --unit ns --price-per-hour 2.24 -- gmx mdrun -deffnm bench
tach report runs/*.summary.json
```

One static Go binary, standard library only. It shells out to `dcgmi`, so there is nothing to link.

## Requirements

- `dcgmi` on `PATH` (installed with DCGM; present on the AWS Deep Learning AMIs).
- For profiling fields: `nv-hostengine` running (`sudo systemctl --now enable nvidia-dcgm`) on a GPU DCGM profiles. With DCGM 4.7 that was every GPU measured: H100, RTX PRO 6000, L40S and a GeForce RTX 5090, with the service running as its own `nvidia-dcgm` account. Where profiling is unavailable tach records device-level fields only and says so. If `dcgmi` cannot read the GPUs at all (usually `nv-hostengine` not running), tach stops before starting the command and prints dcgmi's error.

## Build

```
make build          # bin/tach
make build-arm64    # bin/tach-linux-arm64, static (g5g)
```

Plain `go build .` also works. `make test` and `make lint` run the checks CI runs.

## Profiles

| Profile | DCGM profiling fields | Use |
| --- | --- | --- |
| `triage` (default) | sm_active, sm_occupancy, tensor_active, dram_active, fp64_active, fp32_active, tensor_imma_active, tensor_hmma_active | Right-sizing: busy, tensor use, FP64 need, memory-bound |
| `hpc` | sm_active, sm_occupancy, dram_active, fp64_active, fp32_active, tensor_active, tensor_imma_active, tensor_hmma_active | Simulation codes: compute vs memory, FP64 vs FP32 |
| `inference` | sm_active, dram_active, tensor_active, fp16_active | Inference engines: are the tensor cores fed |

Every profile adds device fields: power_w, sm_clock_mhz, fb_used_mib, fb_total_mib, gpu_util_pct, gpu_temp_c. `--pcie` adds pcie_tx_bps and pcie_rx_bps (fields 1009/1010) and raises the interval to 1 s, because PCIe counters are a separate metric group.

Not every GPU supports every field. The L40S (Ada) has no `fp64_active`, and DCGM rejects a whole watch set that contains an unsupported field, so tach checks the set first, drops what the GPU does not support, warns, and lists it as `unsupported_fields` in the summary; findings that need a dropped field are skipped. Where DCGM multiplexes fields across metric groups some samples can come back blank; blanks are counted as missing, not as zero. Blackwell FP8/FP4 work is reported inside tensor_active; there is no separate field.

## Output

- `tach-<unix>.csv`: one row per sample per entity (`timestamp, elapsed_s, entity_type, entity_id, <fields>`). Blank cells are missing samples.
- `<csv>.summary.json`: per-entity mean/p50/p95/min/max, energy, per-unit figures, findings and a verdict.
- A human summary on stderr.

The summary's main keys:

| Key | Meaning |
| --- | --- |
| `tach_version`, `profile`, `command`, `exit_code`, `wall_seconds`, `interval_ms`, `dcp` | the run |
| `entities[]` | one per GPU or MIG instance: `type` (`GPU`, `GPU-I`), `id`, `samples`, `fields` (per-field `n`, `missing`, `mean`, `p50`, `p95`, `min`, `max` over the whole run), `busy_fraction` and `busy_fields` (the same stats over samples with sm_active ≥ 0.05) |
| `energy_joules`, `energy_method`, `energy_note` | energy and how it was measured; with `energy_method: none` energy is unavailable and `energy_joules` is 0 |
| `pcie_linerate_gbs`, `pcie_link`, `pcie_linerate_source` | with `--pcie` |
| `unsupported_fields`, `notes` | fields the GPU lacks; anything tach had to say about the run |
| `entities[].name`, `fp64_scale` | the GPU's name from DCGM; the factor applied to `fp64_active` (absent if unknown) |
| `samples_expected`, `sample_coverage`, `sampling_gaps[]` (`start_s`, `end_s`, `reason`) | how much of the run was sampled; each stretch without samples and dmon's error for it |
| `work`, `unit`, `price_per_hour`, `per_unit` (`seconds`, `joules`, `dollars`) | from `--work`/`--unit`/`--price-per-hour` or `tach annotate` |
| `findings[]` | `code` (stable identifier, as in the table below) and `text` (for people; may change) |
| `verdict` | the findings as one line |

`testdata/contract/summary-fields.txt` lists every path, and a test keeps it current: paths are added, never renamed or removed.

Energy comes from the DCGM energy counter (`DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION`) as a start/stop delta per whole GPU. It includes anything else running on those GPUs. When the counter is unavailable tach integrates sampled power and records `energy_method: power-integral`.

If `dcgmi dmon` exits mid-run, or stays alive but prints nothing for the larger of 15 s and ten intervals, tach warns with dmon's own error, records the stretch in `sampling_gaps`, and starts dmon again (backing off up to 30 s while it keeps failing). `sample_coverage` says how much of the run the samples cover.

On a freshly launched instance, unattended-upgrade can restart `nvidia-dcgm` within the first half hour (needrestart, after library upgrades). tach recovers in about 2 s and records each gap, with a hint naming that cause. For gap-free runs, stop it first: `sudo systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer`.

tach's exit code is the wrapped command's exit code; a command killed by signal N gives 128+N, as a shell reports it.

## Findings

Findings are heuristics over GPU-level means. The CSV is the ground truth.

`starved` judges the whole run, and says which kind it is: long idle phases (waiting on data or the host), or work in nearly every sample at low SM activity (kernels too small for the GPU, or launch/CPU-bound). The other findings judge the **busy samples** (sm_active ≥ 0.05), so a job that spends most of its time loading data or a model is still read for what it does on the GPU. Each entity records `busy_fraction` and `busy_fields` (stats over the busy samples) next to the whole-run `fields`.

**FP64 on reduced-FP64 GPUs.** On 1:64 parts (RTX PRO, GeForce, and the L-series where the field exists) DCGM reports `fp64_active` as a share of a *full-rate* FP64 pipe: an RTX 5090 with its FP64 units saturated (2.0 TFLOP/s) reads 0.0156 = 1/64. tach reads the GPU's name from `dcgmi discovery -l`, records it per entity, looks it up in its [GPU arithmetic reference](#gpu-arithmetic-reference), and multiplies by `fp64_scale` (64 there, 1 on FP64-class parts) before judging FP64; MIG instances take their parent GPU's scale. On those parts `fp64_required` means at least half the GPU's own FP64 units were busy. Where the scale is not yet measured (B300, GB300, Rubin), `fp64_ratio` is recorded without `fp64_scale` and the FP64 verdicts are withheld, with a note. A GPU missing from the table reads unscaled, with a note.

FP64 activity is `fp64_active` plus FP64 on tensor cores, estimated as `tensor_active` minus `tensor_hmma_active` and `tensor_imma_active`. On an H100 an FP64 DGEMM runs on the tensor cores and shows only there (`fp64_active` reads 0), while BF16, FP16 and TF32 count as hmma. GPUs that lack a field drop it; on such a GPU (the L40S has no `fp64_active`), FP64 need is reported only when it can be measured.

| Code | Condition | Reading |
| --- | --- | --- |
| `starved` | sm_active < 0.30 | GPU mostly idle; check data loading and host-side work first |
| `pcie_bound` | starved and PCIe p95 ≥ 60% of line rate | Input-bound or host-device round-trips |
| `low_occupancy` | sm_active ≥ 0.50, sm_occupancy < 0.25, no pipe ≥ 0.40 | Small kernels or batches; batch up or share the GPU (MPS/MIG). Not reported for saturated GEMMs, which run few warps per SM by design |
| `memory_bound` | dram_active ≥ 0.50, all pipes < 0.30 | Choose on memory bandwidth, not FLOPs |
| `fp64_required` | FP64 activity ≥ 0.05 | Needs 1:2 FP64 (A100, H100/H200, B200) |
| `fp64_unused` | FP64 activity < 0.01, and FP64 is measurable on this GPU | No FP64-class GPU needed |
| `fp64_light` | 1:64-FP64 GPU, its FP64 units 1–50% busy | Uses FP64 but isn't limited by it here; compare time per unit before buying FP64 capacity |
| `fp64_unmeasured` | SMs ≥ 0.50 busy, every measured pipe < 0.10, and fp64_active absent or ~0 | This GPU's counters do not show the work (FP64 on an L40S; DGEMM on RTX PRO/GeForce Blackwell, which runs as FP64 tensor ops no ratio counter sees); check the code's precision |
| `tensor_idle` | tensor_active < 0.05 while busy, not FP64-bound or unmeasured, not `hpc` profile | Likely FP32; try BF16 or TF32 |
| `memory_headroom` | peak fb_used < 25% of installed | A smaller GPU or MIG slice fits |
| `no_dcp` | profiling fields unavailable | Device-level read only |
| `no_samples` | dcgmi returned no data during the run | Nothing measured; dcgmi's message is in `notes` |
| `partial_sampling` | samples cover < 90% of a run of 30 s or more | dcgmi dmon stopped mid-run (`sampling_gaps` gives when and why); the other findings describe the sampled part only |

## GPU arithmetic reference

`tach gpus` prints the table tach uses: NVIDIA's dense peak rates at boost clock (TFLOP/s; INT8 in TOP/s), the FP32:FP64 ratio, and how `fp64_active` is scaled on each GPU. AWS families are listed where EC2 offers the GPU (December 2026). Sources, the AWS catalogue and the measurements behind the scale column are on [#93](https://github.com/scttfrdmn/tach/issues/93). Rows without published rates only classify a family and are not shown.

<!-- gpu-table:begin (generated: go test -run TestReadmeGPUTable -update) -->
| GPU | AWS | CC | FP64 | FP64 TC | FP32 | TF32 | BF16/FP16 | FP8 | FP4 | INT8 | FP32:FP64 | Memory | `fp64_active` scale |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| V100 SXM2 | p3dn | 7.0 | 7.8 | – | 15.7 | – | 125 | – | – | – | 1:2 | 32 GB, 0.9 TB/s | 1 (own pipe) |
| V100 PCIe |  | 7.0 | 7 | – | 14 | – | 112 | – | – | – | 1:2 | 32 GB, 0.9 TB/s | 1 (own pipe) |
| V100S PCIe |  | 7.0 | 8.2 | – | 16.4 | – | 130 | – | – | – | 1:2 | 32 GB, 1.134 TB/s | 1 (own pipe) |
| A100 80GB | p4de | 8.0 | 9.7 | 19.5 | 19.5 | 156 | 312 | – | – | 624 | 1:2 | 80 GB, 2.039 TB/s | 1 (own pipe) |
| A100 40GB | p4d | 8.0 | 9.7 | 19.5 | 19.5 | 156 | 312 | – | – | 624 | 1:2 | 40 GB, 1.555 TB/s | 1 (own pipe) |
| A30 |  | 8.0 | 5.2 | 10.3 | 10.3 | 82 | 165 | – | – | 330 | 1:2 | 24 GB, 0.933 TB/s | 1 (own pipe) |
| H100 PCIe |  | 9.0 | 26 | 51 | 51 | 378 | 756 | 1513 | – | 1513 | 1:2 | 80 GB, 2 TB/s | 1 (own pipe) |
| H100 NVL |  | 9.0 | 30 | 60 | 60 | 417 | 835 | 1670 | – | 1670 | 1:2 | 94 GB, 3.9 TB/s | 1 (own pipe) |
| H100 SXM | p5 | 9.0 | 34 | 67 | 67 | 494 | 990 | 1979 | – | 1979 | 1:2 | 80 GB, 3.35 TB/s | 1 (own pipe) |
| H200 NVL |  | 9.0 | 30 | 60 | 60 | 417 | 835 | 1670 | – | 1670 | 1:2 | 141 GB, 4.8 TB/s | 1 (own pipe) |
| H200 SXM | p5e, p5en | 9.0 | 34 | 67 | 67 | 494 | 990 | 1979 | – | 1979 | 1:2 | 141 GB, 4.8 TB/s | 1 (own pipe) |
| GH200 |  | 9.0 | 34 | 67 | 67 | 494 | 990 | 1979 | – | 1979 | 1:2 | 96 GB, 4 TB/s | 1 (own pipe) |
| B200 | p6-b200 | 10.0 | 37 | 37 | 75 | 1100 | 2250 | 4500 | 9000 | 4500 | 1:2 | 180 GB, 7.7 TB/s | 1 (own pipe) |
| GB200 | p6e-gb200 | 10.0 | 40 | 40 | 80 | 1250 | 2500 | 5000 | 10000 | 5000 | 1:2 | 186 GB, 8 TB/s | 1 (own pipe) |
| Rubin | p7-rubin, p7-verarubin | 10.7 | 33 | – | 130 | 2000 | 4000 | 17500 | 35000 | 250 | 1:4 | 288 GB, 22 TB/s | not measured yet |
| B300 | p6-b300 | 10.3 | 1.2 | 1.2 | 75 | 1100 | 2250 | 4500 | 14000 | 153.5 | 1:64 | 270 GB, 7.7 TB/s | not measured yet |
| GB300 | p6e-gb300 | 10.3 | 1.3 | 1.3 | 80 | 1250 | 2500 | 5000 | 15000 | 165 | 1:64 | 279 GB, 8 TB/s | not measured yet |
| T4 | g4dn | 7.5 | 0.254 | – | 8.1 | – | 65 | – | – | 130 | 1:32 | 16 GB, 0.32 TB/s | 32 (by architecture) |
| T4G | g5g | 7.5 | 0.254 | – | 8.1 | – | 16.3 | – | – | 32.5 | 1:32 | 16 GB, 0.32 TB/s | 32 (by architecture) |
| TITAN RTX |  | 7.5 | 0.51 | – | 16.3 | – | 130.5 | – | – | 261 | 1:32 | 24 GB, 0.672 TB/s | 32 (by architecture) |
| Quadro RTX 8000 |  | 7.5 | 0.51 | – | 16.3 | – | 130.5 | – | – | 261 | 1:32 | 48 GB, 0.672 TB/s | 32 (by architecture) |
| Quadro RTX 6000 |  | 7.5 | 0.51 | – | 16.3 | – | 130.5 | – | – | 261 | 1:32 | 24 GB, 0.672 TB/s | 32 (by architecture) |
| A10G | g5 | 8.6 | 0.547 | – | 35 | 35 | 70 | – | – | 140 | 1:64 | 24 GB, 0.6 TB/s | 64 (by architecture) |
| A10 |  | 8.6 | 0.488 | – | 31.2 | 62.5 | 125 | – | – | 250 | 1:64 | 24 GB, 0.6 TB/s | 64 (by architecture) |
| A40 |  | 8.6 | 0.584 | – | 37.4 | 74.8 | 149.7 | – | – | 299.3 | 1:64 | 48 GB, 0.696 TB/s | 64 (by architecture) |
| A16 (per GPU) |  | 8.6 | 0.07 | – | 4.5 | 9 | 17.9 | – | – | 35.9 | 1:64 | 16 GB, 0.2 TB/s | 64 (by architecture) |
| RTX A6000 |  | 8.6 | 0.605 | – | 38.7 | 77.4 | 154.8 | – | – | 309.7 | 1:64 | 48 GB, 0.768 TB/s | 64 (by architecture) |
| L4 | g6, gr6, g6f, gr6f | 8.9 | 0.473 | – | 30.3 | 60 | 121 | 242 | – | 242 | 1:64 | 24 GB, 0.3 TB/s | 64 (by architecture) |
| L40S | g6e | 8.9 | 1.43 | – | 91.6 | 183 | 362 | 733 | – | 733 | 1:64 | 48 GB, 0.864 TB/s | 64 (by architecture) |
| L40 |  | 8.9 | 1.414 | – | 90.5 | 90.5 | 181 | 362 | – | 362 | 1:64 | 48 GB, 0.864 TB/s | 64 (by architecture) |
| RTX 6000 Ada |  | 8.9 | 1.42 | – | 91.1 | 182.1 | 364 | 728.5 | – | 728.5 | 1:64 | 48 GB, 0.96 TB/s | 64 (by architecture) |
| RTX PRO 6000 Blackwell Server | g7e | 12.0 | 1.875 | – | 120 | 234 | 500 | 1000 | 2000 | – | 1:64 | 96 GB, 1.597 TB/s | 64 (same chip) |
| RTX PRO 6000 Blackwell Max-Q |  | 12.0 | 1.71 | – | 109.7 | 219.5 | 438.9 | 877.9 | 1755.7 | 877.9 | 1:64 | 96 GB, 1.792 TB/s | 64 (same chip) |
| RTX PRO 6000 Blackwell Workstation |  | 12.0 | 1.97 | – | 126 | 251.9 | 503.8 | 1007.6 | 2015.2 | 1007.6 | 1:64 | 96 GB, 1.792 TB/s | 64 (same chip) |
| RTX PRO 4500 Blackwell Server | g7 | 12.0 | 0.8 | – | 51 | 101.5 | 203 | 405.5 | 800 | – | 1:64 | 32 GB, 0.8 TB/s | 64 (by architecture) |
| RTX PRO 5000 Blackwell |  | 12.0 | 1.02 | – | 65 | – | – | – | 1032 | – | 1:64 | 48 GB, 1.344 TB/s | 64 (by architecture) |
| RTX PRO 4500 Blackwell |  | 12.0 | 0.79 | – | 51 | – | – | – | 808.5 | – | 1:64 | 32 GB, 0.896 TB/s | 64 (by architecture) |
| RTX PRO 4000 Blackwell |  | 12.0 | 0.58 | – | 37 | – | – | – | 589 | – | 1:64 | 24 GB, 0.672 TB/s | 64 (by architecture) |
| GeForce RTX 5090 |  | 12.0 | 1.64 | – | 104.8 | 104.8 | 209.5 | 419 | 1676 | 838 | 1:64 | 32 GB, 1.792 TB/s | 64 (measured) |
| GeForce RTX 4090 |  | 8.9 | 1.29 | – | 82.6 | 82.6 | 165.2 | 330.3 | – | 660.6 | 1:64 | 24 GB, 1.008 TB/s | 64 (by architecture) |
| GeForce RTX 3090 |  | 8.6 | 0.556 | – | 35.6 | 35.6 | 71.2 | – | – | 284.7 | 1:64 | 24 GB, 0.936 TB/s | 64 (by architecture) |
<!-- gpu-table:end -->

- **Sparsity.** NVIDIA's headline tensor figures assume 2:4 sparsity and are twice these, except FP4 on B300, GB300 and Rubin, which NVIDIA quotes dense separately.
- **Where the figures come from.** Every rate is a dense peak from NVIDIA, except FP64 on the professional and client parts, which NVIDIA does not publish; there it is FP32 divided by the ratio. V100 and Turing have no BF16; their BF16/FP16 column is FP16. That derivation is confirmed by a saturating FP64 kernel on an RTX 5090: 2.01 TF, 100% of 170 SMs × 2 FP64 units × clock.
- **GeForce tensor rates.** TF32, and FP16/BF16/FP8 with FP32 accumulate, run at half the FP16-accumulate rate NVIDIA headlines; the GeForce rows list the half rates. Measured on an RTX 5090: BF16 GEMM 221 TF at `tensor_active` 0.47; FP16-accumulate GEMM 318 TF at 0.90. Expect `tensor_active` near 0.5 at saturation there. PyTorch's FP8 GEMM reached 587 TF, above the FP32-accumulate figure. The professional parts (RTX PRO, L40S, RTX 6000 Ada) run FP32 accumulate at full rate: 399 TF BF16 measured on an RTX PRO 6000. NVIDIA's own sheets give the A10G and L40 half the tensor rate of the A10 and L40S, and the T4G a quarter of the T4's; neither is measured yet.
- **FP64 matrix work.** Hopper's FP64 tensor cores run DGEMM at twice the vector rate, and show in `tensor_active`. Blackwell's FP64 tensor rate equals its vector rate. On 1:64 parts cuBLAS runs DGEMM as FP64 tensor ops at about the scalar rate (RTX 5090: 1.74 TF), and no DCGM ratio counter sees them: `fp64_unmeasured`.
- **FP64 emulation.** cuBLAS can emulate DGEMM on the integer tensor cores (Ozaki scheme, opt-in from CUDA 13.0 Update 2, e.g. `CUBLAS_EMULATE_DOUBLE_PRECISION=1`). On an RTX 5090 that ran DGEMM at 14.8 TF, 8.5× native, and DCGM saw only INT8 tensor activity, which tach does not attribute to FP64 ([#96](https://github.com/scttfrdmn/tach/issues/96)). So the precision gate applies to scalar FP64 (molecular dynamics, most stencils); a DGEMM/ZGEMM-dominated FP64 code may run well on a 1:64 part with emulation. Compare time per result. B300 cuts INT8 as well, and Rubin delivers FP64 matrix rates only by emulation.

## Per-unit figures and reports

`--work N --unit U --price-per-hour P` adds seconds, joules and dollars per unit. The work count is often known only after the run (ns/day from a GROMACS log, samples from a training log), so it can be added later:

```
tach annotate --work 12.5 --unit ns --price-per-hour 2.24 tach-1729790000.csv.summary.json
tach report --format md runs/*.summary.json
```

`report` sorts by cost per unit when every run has a price, otherwise by time per unit, otherwise by wall time.

## vGPU and MPS

**vGPU guests** (e.g. g6f, a fractional L4) are not profiled by DCGM. tach falls back to device fields (`dcp: false`, `no_dcp`) and skips the bottleneck findings. Measured on a g6f.2xlarge (L4-6Q): power and the energy counter can be blank there too, and energy is then reported as unavailable (`energy_method: none`). On a time-sliced vGPU, `gpu_util_pct` read 0 in most samples while work progressed, so don't read it as busy time.

**MPS** shares one GPU among processes, and DCGM measures the whole GPU, so tach does too: there is no per-process attribution. Put the processes' combined work in `--work` (e.g. total ns across all N simulations), and the per-unit figures say what the card delivers. Measured on an RTX PRO 6000 with GROMACS at N = 1/2/4/8: sm_active rose 0.47 → 0.86 while aggregate ns/day flattened after N = 4 (3953 → 4008) and J/ns rose 11%. The knee in J/ns or s/ns is the packing to use. `utilization.gpu` read 96–98% at every N.

## MIG

`--entities i:0,i:1` (passed to `dcgmi -i`; DCGM also accepts `instance:1` and `0/*` for all instances on GPU 0) measures MIG instances. DCGM attributes profiling fields per instance, so each `GPU-I` entity has its own `sm_active` (busy fraction) and `tensor_active`. Per instance, `gpu_util_pct` is N/A and `power_w` is the whole GPU's power repeated. Energy and PCIe are whole-GPU only: with instance-only entities tach reads the energy counter of the parent GPU(s), found with `dcgmi discovery -c`, once per GPU, and says so in `energy_note`.

## Instance type and PCIe line rate

tach reads the instance type from EC2 metadata (IMDSv2, 400 ms timeout); `--instance` overrides it and `--no-imds` skips the lookup.

With `--pcie`, the line rate per direction that `pcie_bound` compares against comes from, in order:

1. `--pcie-linerate` (GB/s), recorded as `pcie_linerate_source: "flag"`.
2. The link DCGM reports, read once at start: max link generation (field 235) times current width (field 238), using the slowest of the GPUs measured (with MIG instances only, their parent GPUs). Not the current generation, which idles down (an idle RTX PRO 6000 reports Gen1). Per lane after encoding: Gen1 0.25, Gen2 0.5, Gen3 0.985, Gen4 1.969, Gen5 3.938, Gen6 7.563 GB/s, so Gen5 x16 is 63 GB/s and Gen4 x8 is 15.75. The summary records the link as `pcie_link` (e.g. `"gen4 x8"`) and `pcie_linerate_source: "dcgm-link"`. The link can be narrower than the instance family suggests: the L40S on g6e.xlarge negotiates Gen4 x8.
3. When DCGM does not report the link, the instance family (`pcie_linerate_source: "instance-table"`): 15.75 GB/s (Gen3 x16) for g4dn and g5g; 31.5 GB/s (Gen4 x16) for g5, g6, g6e, gr6, p4d; 63 GB/s (Gen5 x16) otherwise.

`pcie_rx_bps` is host→device and `pcie_tx_bps` is device→host (the GPU's view), in bytes per second including protocol overhead: measured pinned copies read 7-12% above the payload rate on an RTX PRO 6000 and an L40S.

The link rate is an upper bound, not the rate a host can reach. On p5.4xlarge the H100 reports a Gen5 x16 link (63 GB/s), yet pinned copies reached only 14 GB/s host→device and 7 GB/s device→host, so `pcie_bound` cannot fire there against the link rate. For an accurate `pcie_bound`, measure a baseline once per instance type: run pinned copies under `tach --pcie` (`scripts/hw/pcie_copy.cu`), and pass the larger of the p95 `pcie_rx_bps` and `pcie_tx_bps` it records, in GB/s, as `--pcie-linerate`. Use the counters, not the copy's payload rate, because `pcie_bound` compares the counters, overhead included.

## Validation status

Measured with DCGM 4.7 on four GPUs: H100 (p5.4xlarge), RTX PRO 6000 Blackwell (g7e.2xlarge), L40S (g6e.xlarge) and GeForce RTX 5090. DCGM 4.8.0, which prints numeric field IDs in dmon's headers, has been measured on L4 (g6.4xlarge, 4×L4 g6.12xlarge) and L40S (g6e.2xlarge): full coverage, with the same unsupported fields on Ada.

| Checked on hardware | Result |
| --- | --- |
| `dcgmi dmon` output and pipe behaviour | parser matches; no buffering on a pipe; exits ~0.5 s after SIGINT |
| Idle run | `starved` |
| PCIe fields | bytes/s including protocol overhead; `rx` host→device, `tx` device→host |
| Energy counter | within 0.2–0.7% of integrated power on 60–180 s runs |
| FP32 / BF16 / FP64 matmul | `tensor_idle` / no tensor finding / `fp64_required` (H100) or `fp64_unmeasured` (RTX PRO 6000, L40S, RTX 5090) |
| Sampling blanks at 1 s and 200 ms | none on any of the four |
| MIG 2× and 4× | per-instance rows; energy from the parent GPU |

Raw captures are in `testdata/real/`, and `TestParseRealCaptures` and `busy_test.go` replay them. Still open: a real HPC code (GROMACS), and the device-only fallback on a GPU DCGM does not profile; every GPU measured was fully profiled. Tracked in [#6](https://github.com/scttfrdmn/tach/issues/6).

## License

Copyright 2026 Scott Friedman. Licensed under the [Apache License, Version 2.0](LICENSE).

Changes are recorded in [CHANGELOG.md](CHANGELOG.md), following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html); tach is on 0.x.
