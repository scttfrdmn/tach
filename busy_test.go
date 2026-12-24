// Copyright 2026 Scott Friedman
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/csv"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// knownFields maps every column name tach can write to its field.
func knownFields() map[string]field {
	m := map[string]field{}
	for _, fs := range profiles {
		for _, f := range fs {
			m[f.Name] = f
		}
	}
	for _, f := range append(append([]field{}, deviceFields...), fPCIeTX, fPCIeRX) {
		m[f.Name] = f
	}
	return m
}

// replayCSV rebuilds tach's per-entity series from one of its CSVs, so a real
// capture can be re-summarised and re-analysed with the current code.
func replayCSV(t *testing.T, path string) ([]field, map[string]*series) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	known := knownFields()
	var fields []field
	for _, name := range recs[0][4:] {
		fl, ok := known[name]
		if !ok {
			t.Fatalf("%s: unknown column %q", path, name)
		}
		fields = append(fields, fl)
	}
	data := map[string]*series{}
	for _, r := range recs[1:] {
		key := r[2] + "/" + r[3]
		sr := data[key]
		if sr == nil {
			sr = &series{EntType: r[2], EntID: r[3], Vals: make([][]float64, len(fields))}
			data[key] = sr
		}
		el, _ := strconv.ParseFloat(r[1], 64)
		sr.T = append(sr.T, el)
		for i, c := range r[4:] {
			v := math.NaN()
			if c != "" {
				v, _ = strconv.ParseFloat(c, 64)
			}
			sr.Vals[i] = append(sr.Vals[i], v)
		}
	}
	return fields, data
}

func replaySummary(t *testing.T, name, profile string) *Summary {
	t.Helper()
	return replaySummaryOn(t, name, profile, "")
}

// replaySummaryOn replays a capture as if DCGM had named the GPU gpuName,
// which sets the FP64 scale as a live run would (#90).
func replaySummaryOn(t *testing.T, name, profile, gpuName string) *Summary {
	t.Helper()
	fields, data := replayCSV(t, filepath.Join("testdata", "real", name))
	s := &Summary{Profile: profile, DCP: true, Entities: entitySummaries(fields, data)}
	if gpuName != "" {
		// A MIG capture's instances all sit on GPU 0.
		parents := map[string]string{}
		for _, e := range s.Entities {
			if e.Type == "GPU-I" {
				parents[e.ID] = "0"
			}
		}
		recordGPUNames(s, map[string]string{"0": gpuName}, parents)
	}
	s.analyze()
	return s
}

// TestBusyPhaseFromRealRun replays the g7e.2xlarge (RTX PRO 6000) FP64 matmul
// that exposed #55: ~95 s of first-time `import torch` with the GPU idle,
// then ~30 s of FP64 GEMM with sm_active 0.99 and every pipe at 0.
func TestBusyPhaseFromRealRun(t *testing.T) {
	s := replaySummary(t, "g7e.2xlarge-v2-matmul-fp64.csv", "triage")
	f, ok := s.busyFraction()
	if !ok || f < 0.15 || f > 0.30 {
		t.Fatalf("busy fraction %v (%v)", f, ok)
	}
	got := "," + codes(s) + ","
	for _, want := range []string{"starved", "fp64_unmeasured"} {
		if !strings.Contains(got, ","+want+",") {
			t.Errorf("missing %s in %s", want, got)
		}
	}
	if strings.Contains(got, ",fp64_unused,") {
		t.Errorf("fp64_unused on an FP64 code: %s", got)
	}
	if !strings.Contains(s.Findings[0].Text, "idle in") {
		t.Errorf("starved text does not give the idle share: %q", s.Findings[0].Text)
	}
	// The work samples include the ramp into the GEMM, hence 0.90 not 0.99.
	if sm := s.Entities[0].BusyFields["sm_active"].Mean; sm < 0.90 {
		t.Errorf("busy-phase sm_active %v", sm)
	}
}

// TestFindingsOnRealRuns re-analyses captured runs made with the current
// profile and checks the findings each should give.
func TestFindingsOnRealRuns(t *testing.T) {
	cases := []struct {
		csv           string
		want, notWant []string
		gpu           string // as DCGM names it; sets the FP64 scale
	}{
		{"g7e.2xlarge-v2-matmul-bf16.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle", "starved"}, ""},
		{"g7e.2xlarge-v2-matmul-fp32.csv", []string{"tensor_idle"}, []string{"low_occupancy", "fp64_unmeasured"}, ""},
		{"ceres-rtx5090-matmul-bf16.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}, ""},
		{"ceres-rtx5090-matmul-fp64.csv", []string{"fp64_unmeasured"}, []string{"fp64_unused", "tensor_idle", "low_occupancy"}, ""},
		{"ceres-rtx5090-idle.csv", []string{"starved"}, []string{"fp64_unmeasured", "low_occupancy"}, ""},
		// H100 (p5.4xlarge), DCGM 4.8.0, tach v0.1.3: FP64 DGEMM runs on the
		// tensor cores (tensor 0.95, hmma 0, fp64_active 0), so FP64 work must
		// come from the unclaimed tensor share (#50).
		{"p5.4xlarge-v013-matmul-fp64.csv", []string{"fp64_required"}, []string{"fp64_unused", "fp64_unmeasured", "tensor_idle", "low_occupancy"}, ""},
		{"p5.4xlarge-v013-matmul-bf16.csv", []string{"fp64_unused"}, []string{"fp64_required", "low_occupancy", "tensor_idle"}, ""},
		{"p5.4xlarge-v013-matmul-fp32.csv", []string{"tensor_idle", "fp64_unused"}, []string{"fp64_required", "low_occupancy"}, ""},
		// Downstream H100 runs (tach v0.1.3, DCGM 4.8.0, --profile hpc, #86).
		// Amber DPFP drives the scalar FP64 pipe. LAMMPS KOKKOS DP barely
		// does (fp64 0.029, every pipe measured): low intensity, not unmeasurable.
		{"p5.4xlarge-v013-amber-dpfp-stmv.csv", []string{"fp64_required"}, []string{"fp64_unused", "fp64_unmeasured"}, ""},
		{"p5.4xlarge-v013-lammps-dp-rhodo.csv", []string{"low_occupancy"}, []string{"fp64_unmeasured", "fp64_unused", "fp64_required"}, "NVIDIA H100 80GB HBM3"},
		// 1:64-FP64 GPUs: fp64_active is a share of a full-rate pipe (#90).
		// RTX 5090 with its FP64 units saturated (2.01 TFLOP/s) reads 1/64.
		{"ceres-rtx5090-fma-fp64.csv", []string{"fp64_required"}, []string{"fp64_unused", "fp64_unmeasured", "fp64_light"}, "NVIDIA GeForce RTX 5090"},
		{"ceres-rtx5090-fma-fp32.csv", []string{"fp64_unused"}, []string{"fp64_required", "fp64_light"}, "NVIDIA GeForce RTX 5090"},
		// LAMMPS KOKKOS DP on an RTX PRO 6000: fp64 0.00595 = ~38% of its FP64
		// units. Recorded (v0.1.2) as fp64_unmeasured; it uses FP64, lightly.
		{"g7e.2xlarge-v012-lammps-dp-rhodo.csv", []string{"fp64_light"}, []string{"fp64_unused", "fp64_required", "fp64_unmeasured"}, "NVIDIA RTX PRO 6000 Blackwell Server Edition"},
		// Amber SPFP (fp64 ~0.0004, ~3% of the FP64 units) and OpenMM (~0.001,
		// ~6.5%) on the RTX PRO 6000: recorded as fp64_unused, but they do use
		// FP64 a little.
		{"g7e.2xlarge-v012-amber-spfp.csv", []string{"fp64_light"}, []string{"fp64_unused", "fp64_required"}, "NVIDIA RTX PRO 6000 Blackwell Server Edition"},
		{"g7e.2xlarge-v013-openmm.csv", []string{"fp64_light"}, []string{"fp64_unused", "fp64_required"}, "NVIDIA RTX PRO 6000 Blackwell Server Edition"},
		// The RTX PRO 6000 FP64 DGEMM reads 0 on every pipe even scaled.
		{"g7e.2xlarge-v2-matmul-fp64.csv", nil, []string{"fp64_unused", "fp64_required", "fp64_light"}, "NVIDIA RTX PRO 6000 Blackwell Server Edition"},
		// RTX 5090 tensor formats (#93). GeForce runs FP32-accumulate BF16/FP16
		// and TF32 at half rate, so saturated GEMMs read tensor_active ~0.45:
		// still above thPipeBusy, so no low_occupancy at occupancy ~0.06-0.11.
		{"ceres-rtx5090-matmul-tf32.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}, "NVIDIA GeForce RTX 5090"},
		{"ceres-rtx5090-matmul-fp16.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}, "NVIDIA GeForce RTX 5090"},
		{"ceres-rtx5090-matmul-fp16acc16.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}, "NVIDIA GeForce RTX 5090"},
		{"ceres-rtx5090-matmul-fp8.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}, "NVIDIA GeForce RTX 5090"},
		{"ceres-rtx5090-matmul-int8.csv", []string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}, "NVIDIA GeForce RTX 5090"},
		// The same saturated-FP64 capture named as a B300: in the table, but
		// its counter scale is unmeasured, so no FP64 verdict either way (#93).
		{"ceres-rtx5090-fma-fp64.csv", nil, []string{"fp64_required", "fp64_light", "fp64_unused"}, "NVIDIA B300 SXM6 AC"},
		// TITAN RTX (janus): DCGM does not profile it; device-level only.
		{"janus-titanrtx-fma-fp64.csv", nil, []string{"fp64_required", "fp64_light", "fp64_unused", "fp64_unmeasured", "starved"}, "NVIDIA TITAN RTX"},
	}
	for _, c := range cases {
		profile := "triage"
		if strings.Contains(c.csv, "-amber-") || strings.Contains(c.csv, "-lammps-") || strings.Contains(c.csv, "-fma-") || strings.Contains(c.csv, "-openmm") {
			profile = "hpc"
		}
		s := replaySummaryOn(t, c.csv, profile, c.gpu)
		got := "," + codes(s) + ","
		for _, w := range c.want {
			if !strings.Contains(got, ","+w+",") {
				t.Errorf("%s: missing %s in %s", c.csv, w, got)
			}
		}
		for _, w := range c.notWant {
			if strings.Contains(got, ","+w+",") {
				t.Errorf("%s: unexpected %s in %s", c.csv, w, got)
			}
		}
	}
}

// TestStarvedKinds: GROMACS benchMEM on an RTX 5090 has work in nearly every
// sample at sm_active ~0.3 (#63); the g7e FP64 run idles through a cold
// `import torch` first (#55). Both are starved, for different reasons.
func TestStarvedKinds(t *testing.T) {
	g := replaySummary(t, "ceres-rtx5090-gromacs-hpc.csv", "hpc")
	if f, _ := g.busyFraction(); f < 0.9 {
		t.Fatalf("GROMACS busy fraction %v", f)
	}
	if !hasCode(g, "starved") || !strings.Contains(g.Findings[0].Text, "kernels too small") || hasCode(g, "fp64_unmeasured") {
		t.Fatalf("GROMACS: %s / %q", codes(g), g.Findings[0].Text)
	}
	if !hasCode(g, "fp64_unused") {
		t.Fatalf("GROMACS is mixed precision; want fp64_unused, got %s", codes(g))
	}
	d := replaySummary(t, "g7e.2xlarge-v2-matmul-fp64.csv", "triage")
	if !strings.Contains(d.Findings[0].Text, "idle in") || strings.Contains(d.Findings[0].Text, "kernels too small") {
		t.Fatalf("diluted FP64 run: %q", d.Findings[0].Text)
	}
}

// A wholly idle run has no "rest" for the other findings to describe.
func TestStarvedWhollyIdleWording(t *testing.T) {
	s := replaySummary(t, "ceres-rtx5090-idle.csv", "triage")
	if !hasCode(s, "starved") || strings.Contains(s.Findings[0].Text, "describe the rest") {
		t.Fatalf("%q", s.Findings[0].Text)
	}
}

// TestReplayFP64Notes: a GPU whose FP64 counter scale is unmeasured says so;
// a GPU DCGM does not profile gets no FP64-ratio note (#94).
func TestReplayFP64Notes(t *testing.T) {
	b := replaySummaryOn(t, "ceres-rtx5090-fma-fp64.csv", "hpc", "NVIDIA B300 SXM6 AC")
	if b.FP64Ratio != 64 || b.FP64Scale != 0 || len(b.Notes) != 1 || !strings.Contains(b.Notes[0], "FP64 verdicts withheld") {
		t.Errorf("B300: ratio %v scale %v notes %q", b.FP64Ratio, b.FP64Scale, b.Notes)
	}
	j := replaySummaryOn(t, "janus-titanrtx-fma-fp64.csv", "hpc", "NVIDIA Graphics Device")
	if len(j.Notes) != 0 {
		t.Errorf("no fp64_active sampled, yet notes %q", j.Notes)
	}
}
