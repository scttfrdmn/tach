# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Per-entity `name` (from `dcgmi discovery -l`), `fp64_scale`, and a `fp64_light` finding for
  FP64 code on a 1:64 GPU that uses FP64 without being limited by it (#90).
- **GPU arithmetic reference** (#93): `tach gpus` prints, and README.md carries, NVIDIA's dense
  peak FP64, FP64 tensor, FP32, TF32, BF16/FP16, FP8, FP4 and INT8 rates, memory and FP32:FP64
  ratio for V100 through Rubin, with the AWS families that offer each GPU. The same table
  classifies GPUs by name for the FP64 scale, replacing the substring list.
- `fp64_ratio` in the summary: the GPU's FP32:FP64 throughput from that table. On a GPU whose FP64
  counter scale is not measured yet (B300, GB300, Rubin, H800), `fp64_ratio` is recorded without
  `fp64_scale` and the FP64 verdicts are withheld, with a note, instead of reading FP64 unscaled.

### Fixed

- **FP64 findings on 1:64-FP64 GPUs** (#90). There DCGM reports `fp64_active` as a share of a
  full-rate pipe, measured on an RTX 5090: saturated FP64 reads 1/64. So `fp64_required` could
  never fire, and `fp64_unused` fired on code keeping up to ~64% of the FP64 units busy (LAMMPS
  double precision on an RTX PRO 6000). tach now scales `fp64_active` by the GPU's FP64 ratio.

- `fp64_unmeasured` no longer fires where the GPU does count FP64 work. LAMMPS KOKKOS double
  precision on an H100 (fp64_active 0.029, every pipe measured) read "FP64 need unknown on this
  GPU" and lost its `low_occupancy` finding. It now applies only when fp64_active is absent or
  reads ~0, as on Ada or for DGEMM on an RTX PRO 6000 (#86).

- MIG instances take their parent GPU's FP64 scale; on a 1:64 GPU such as the RTX PRO 6000 they
  read `fp64_active` unscaled before (#93).

- No "FP64 ratio unknown" note when DCGM does not profile the GPU, since there is no
  `fp64_active` to scale (TITAN RTX, #94).

## [0.1.3] - 2026-12-22

Measured since v0.1.2: DCGM 4.8.0 on L4, 4xL4, L40S and RTX PRO 6000; the device-only
fallback on a vGPU (g6f, L4-6Q); the first runs under MPS; and the root cause of #72.

### Changed

- A sampling gap's reason names the likely cause for dmon's known exit statuses: 235 (host
  engine went away, e.g. `nvidia-dcgm` restarted by unattended-upgrade/needrestart, the cause
  measured for #72), 245 (DCGM request timeout), 242 (no data). README says how to avoid the
  restarts on fresh instances.
- `partial_sampling` is judged only on runs of 30 s or more. dmon's startup alone pushed a 2 s
  run at 200 ms below 90% coverage. `sample_coverage` is still reported for every run.

### Fixed

- Energy is reported as unavailable (`energy_method: none`), not 0 J, when the counter is
  absent and power is blank in every sample, as on a g6f vGPU guest (#8).
- The device-only warning and `no_dcp` text no longer blame "a datacenter GPU and
  nv-hostengine as root": the measured case was a vGPU, on a datacenter GPU with a root host
  engine (#8).
- On a host where DCGM runs but finds no GPUs, tach now says so instead of asking whether
  nv-hostengine is running (DCGM's -35 "empty group", #80).

### Added

- Checked against DCGM 4.8.0, which prints numeric field IDs in dmon headers: no change
  needed; captures added as test fixtures (#76).
- README: vGPU and MPS section, with the measured g6f behaviour and an MPS packing ladder
  (whole-GPU view; put the processes' combined work in `--work`).

## [0.1.2] - 2026-12-20

### Fixed

- **Sampling no longer stops silently partway through a run** (#72). If `dcgmi dmon` exits
  mid-run, or stays alive but prints nothing for the larger of 15 s and ten intervals, tach
  warns with dmon's own error, records the stretch, and starts dmon again with backoff. Seen on
  8x H200 and RTX PRO 6000 runs that sampled only 7-75% of the run with no warning.

### Added

- Summary fields `samples_expected`, `sample_coverage` and `sampling_gaps` (`start_s`,
  `end_s`, `reason`), and a `partial_sampling` finding when samples cover less than 90% of the
  run, so partial data is never presented as whole-run (#72).
- When a silent dmon is restarted, its gap records where it was stuck (`/proc` state and wait
  channel, Linux): a dmon blocked writing to its pipe means tach stopped reading, not DCGM.

### Security

- Built with Go 1.27.5 for [GO-2026-6859](https://pkg.go.dev/vuln/GO-2026-6859) (`net/http`).
  tach runs no HTTP server; the update clears the vulnerability check.

## [0.1.1] - 2026-10-31

### Changed

- **`busy_fraction` and `busy_fields` now count samples with sm_active >= 0.05** ("the GPU
  had work"), not >= 0.30. Idle phases read about 0; GROMACS on an RTX 5090 runs at about 0.3
  throughout, and the old cut split its steady work into "busy" and "idle". Readers of these
  fields should expect higher busy fractions for low-intensity work (#63).

### Fixed

- `starved` says why: the GPU waits on host-device transfers (PCIe-bound); or it had work in
  nearly every sample at low SM activity, so the kernels are too small for the GPU or it waits
  on the host between them; or it had long idle phases. It no longer says "idle most of the
  run" for a GPU that was working the whole time (#63).
- A wholly idle run no longer says "the other findings describe the rest".
- `tach report` prints per-unit figures in plain decimals (`0.00002`, not `2e-05`), adds a
  `findings` column of finding codes to `--format csv`, keeps newlines out of markdown
  cells, and re-analyses only summaries without a verdict (#52).
- The EC2 instance-type lookup has a 400 ms total budget, closes its connection, and rejects
  an oversize or malformed response (#52).

## [0.1.0] - 2026-10-31

First release. Measured with DCGM 4.7 on an H100 (p5.4xlarge), an RTX PRO 6000 Blackwell
(g7e.2xlarge), an L40S (g6e.xlarge) and a GeForce RTX 5090: dmon format and pipe behaviour,
idle, PCIe units and direction, energy counter against integrated power, FP32/BF16/FP64
findings, sampling blanks, and MIG 2x/4x. Raw captures are in `testdata/real/`; results and
what is still open (GROMACS, the no-profiling fallback on real hardware) are on issue #6.

### Added

- **`tach [flags] -- <command>`** wraps a command, samples DCGM through `dcgmi dmon`, and
  passes the command's exit code through (128+N when the command is killed by signal N).
  A Ctrl-C reaches the command once, and sampling continues while the command shuts down.
  Writes a per-sample CSV (blank cells are missing samples, not zeros) and a
  `<csv>.summary.json` with per-entity mean/p50/p95/min/max.
- **Profiles** `triage` (default), `hpc` and `inference`, each a set of DCGM profiling fields
  plus device fields (power, SM clock, framebuffer used/total, GPU utilization, temperature).
  `--pcie` adds PCIe TX/RX (fields 1009/1010) and raises the interval to 1 s.
- **Fields the GPU does not support are dropped, not fatal.** DCGM rejects a whole watch set
  that contains one unsupported field (`fp64_active` on an L40S: "Feature not supported"),
  which left every run on that GPU with no samples. tach now drops such fields, warns, and
  lists them as `unsupported_fields` in the summary.
- **Device-level fallback** when profiling fields are unavailable, recorded as `dcp: false` and
  reported as such rather than as an idle GPU.
- **dcgmi failures are not mistaken for a device-only run.** When `dcgmi` cannot read the GPUs
  (typically no `nv-hostengine`), tach exits 1 before starting the command and prints dcgmi's
  error. If the sampler records nothing during a run, tach warns, keeps dcgmi's message in
  `notes`, and reports the `no_samples` finding with the verdict "no data".
- **Energy** from the DCGM energy counter delta per whole GPU, falling back to integrating
  sampled power (`energy_method: counter | power-integral | none`). The counter is read just
  before the command starts and just after it exits, so short runs are not inflated by tach's
  own startup and closing sample.
- **Heuristic findings and a verdict**: `starved`, `pcie_bound`, `low_occupancy`,
  `memory_bound`, `fp64_required`, `fp64_unused`, `fp64_unmeasured`, `tensor_idle`,
  `memory_headroom`, `no_dcp`, `no_samples`. FP64 activity includes FP64 on tensor cores
  (measured on H100: DGEMM shows only as tensor activity no hmma/imma counter claims), and
  `low_occupancy` is not reported for saturated GEMMs. Thresholds were checked against
  FP32/BF16/FP64 matmul runs on H100, RTX PRO 6000, L40S and GeForce RTX 5090.
- **Findings judge the busy samples.** `starved` uses the whole run and says what share of
  samples was busy; pipe and precision findings use the samples with sm_active ≥ 0.30, so a
  long load or staging phase no longer turns an FP64 job into `fp64_unused`. Summaries gain
  `busy_fraction` and `busy_fields` per entity.
- **Per-unit figures** with `--work`, `--unit` and `--price-per-hour`: seconds, joules and
  dollars per unit. `tach annotate` adds them to an existing summary after the run.
- **`tach report`** compares runs as a Markdown or CSV table, sorted by cost per unit, then
  time per unit, then wall time. It refuses runs that measure different units rather than compare
  unlike quantities.
- **MIG instances** through `--entities` (passed to `dcgmi -i`); energy and PCIe stay
  whole-GPU. With instance-only entities the energy counter is read from the parent GPU(s),
  once per GPU, instead of being lost.
- **Instance type** from EC2 metadata (IMDSv2, 400 ms timeout), and a PCIe line rate inferred
  from the instance family; `--instance`, `--no-imds` and `--pcie-linerate` override.
- **PCIe line rate from the negotiated link.** With `--pcie`, tach reads DCGM's max link gen
  and current width (fields 235/238) and uses the slowest GPU's link (the L40S on g6e.xlarge
  runs Gen4 x8, 15.75 GB/s, not the family's 31.5); the instance table, now Gen3 for
  g4dn/g5g, is the fallback. The summary records `pcie_link` and `pcie_linerate_source`.
- `tach version` prints the version, commit and build date.
