// Copyright 2026 Scott Friedman
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestParseDmonLine(t *testing.T) {
	cases := []struct {
		line  string
		n     int
		ok    bool
		typ   string
		id    string
		nanAt int
	}{
		{"GPU 0     0.812    0.401    N/A", 3, true, "GPU", "0", 2},
		{"GPU-I 3   0.1 0.2 0.3", 3, true, "GPU-I", "3", -1},
		{"#Entity   SMACT  SMOCC", 2, false, "", "", -1},
		{"ID", 2, false, "", "", -1},
		{"GPU 0  0.1", 2, false, "", "", -1}, // short row is rejected, not misaligned
		{"Error: unable to connect", 2, false, "", "", -1},
	}
	for _, c := range cases {
		r, ok := parseDmonLine(c.line, c.n)
		if ok != c.ok {
			t.Fatalf("%q: ok=%v want %v", c.line, ok, c.ok)
		}
		if !ok {
			continue
		}
		if r.EntType != c.typ || r.EntID != c.id {
			t.Fatalf("%q: got %s %s", c.line, r.EntType, r.EntID)
		}
		for i, v := range r.Vals {
			if (i == c.nanAt) != math.IsNaN(v) {
				t.Fatalf("%q: val %d = %v", c.line, i, v)
			}
		}
	}
}

func TestSummarize(t *testing.T) {
	st, ok := summarize([]float64{1, 2, math.NaN(), 3, 4})
	if !ok || st.N != 4 || st.Missing != 1 {
		t.Fatalf("bad counts: %+v", st)
	}
	if st.Mean != 2.5 || st.Min != 1 || st.Max != 4 || st.P50 != 2.5 {
		t.Fatalf("bad stats: %+v", st)
	}
	if math.Abs(st.P95-3.85) > 1e-9 {
		t.Fatalf("p95 = %v", st.P95)
	}
	if _, ok := summarize([]float64{math.NaN()}); ok {
		t.Fatal("all-missing should not be ok")
	}
}

func TestTrapezoid(t *testing.T) {
	// 100 W for 10 s = 1000 J.
	got := trapezoid([]float64{0, 5, 10}, []float64{100, 100, 100})
	if got != 1000 {
		t.Fatalf("got %v", got)
	}
}

func summaryWith(profile string, fields map[string]float64) *Summary {
	e := EntitySummary{Type: "GPU", ID: "0", Samples: 10, Fields: map[string]stat{}}
	for k, v := range fields {
		e.Fields[k] = stat{N: 10, Mean: v, P50: v, P95: v, Min: v, Max: v}
	}
	return &Summary{Profile: profile, DCP: true, Entities: []EntitySummary{e}}
}

func codes(s *Summary) string {
	var c []string
	for _, f := range s.Findings {
		c = append(c, f.Code)
	}
	return strings.Join(c, ",")
}

func TestAnalyze(t *testing.T) {
	cases := []struct {
		name    string
		profile string
		fields  map[string]float64
		want    []string
		notWant []string
	}{
		{"fp64 code", "triage",
			map[string]float64{"sm_active": 0.85, "sm_occupancy": 0.4, "tensor_active": 0.02, "dram_active": 0.3, "fp64_active": 0.2, "fb_used_mib": 6000, "fb_total_mib": 46068},
			[]string{"fp64_required", "memory_headroom"}, []string{"starved", "tensor_idle"}},
		{"fp32 ai", "triage",
			map[string]float64{"sm_active": 0.8, "sm_occupancy": 0.45, "tensor_active": 0.01, "dram_active": 0.35, "fp64_active": 0, "fp32_active": 0.6, "tensor_hmma_active": 0.01, "tensor_imma_active": 0},
			[]string{"tensor_idle", "fp64_unused"}, []string{"fp64_required"}},
		{"hpc profile has no tensor field", "hpc",
			map[string]float64{"sm_active": 0.8, "sm_occupancy": 0.45, "dram_active": 0.7, "fp64_active": 0.0, "fp32_active": 0.1},
			[]string{"memory_bound"}, []string{"tensor_idle"}},
		{"starved", "triage",
			map[string]float64{"sm_active": 0.1, "dram_active": 0.04},
			[]string{"starved"}, nil},
		{"low occupancy, no pipe saturated", "triage",
			map[string]float64{"sm_active": 0.7, "sm_occupancy": 0.1, "tensor_active": 0.3, "fp64_active": 0, "fp32_active": 0.2, "tensor_hmma_active": 0.3, "tensor_imma_active": 0},
			[]string{"low_occupancy"}, []string{"tensor_idle"}},
		// Measured on hardware (#11, testdata/real/), matmul n=8192, DCGM 4.7.0.
		{"H100 FP64 DGEMM: FP64 on tensor cores", "triage",
			map[string]float64{"sm_active": 0.923, "sm_occupancy": 0.114, "tensor_active": 0.91, "dram_active": 0.132, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0, "tensor_imma_active": 0},
			[]string{"fp64_required"}, []string{"fp64_unused", "fp64_unmeasured", "tensor_idle", "low_occupancy"}},
		{"H100 FP64 DGEMM, hpc profile", "hpc",
			map[string]float64{"sm_active": 0.923, "sm_occupancy": 0.114, "tensor_active": 0.91, "dram_active": 0.132, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0, "tensor_imma_active": 0},
			[]string{"fp64_required"}, []string{"fp64_unused"}},
		{"H100 BF16 GEMM", "triage",
			map[string]float64{"sm_active": 0.919, "sm_occupancy": 0.135, "tensor_active": 0.893, "dram_active": 0.244, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0.893, "tensor_imma_active": 0},
			[]string{"fp64_unused"}, []string{"fp64_required", "tensor_idle", "low_occupancy"}},
		{"H100 FP32 GEMM, TF32 off", "triage",
			map[string]float64{"sm_active": 0.908, "sm_occupancy": 0.114, "tensor_active": 0, "dram_active": 0.06, "fp64_active": 0, "fp32_active": 0.775, "tensor_hmma_active": 0, "tensor_imma_active": 0},
			[]string{"tensor_idle", "fp64_unused"}, []string{"low_occupancy", "fp64_required"}},
		{"RTX 5090 BF16 GEMM at peak: tensor_active only 0.477", "triage",
			map[string]float64{"sm_active": 0.977, "sm_occupancy": 0.0607, "tensor_active": 0.477, "dram_active": 0.1, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0.477, "tensor_imma_active": 0},
			[]string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle"}},
		{"RTX 5090 FP64 DGEMM", "triage",
			map[string]float64{"sm_active": 0.984, "sm_occupancy": 0.0614, "tensor_active": 0, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0, "tensor_imma_active": 0},
			[]string{"fp64_unmeasured"}, []string{"fp64_unused", "low_occupancy", "tensor_idle"}},
		// RTX 5090 (Blackwell), torch matmul n=8192: INT8 counts as imma, FP8 as
		// hmma, so neither is mistaken for FP64 on tensor cores.
		{"RTX 5090 INT8 GEMM (619 TOPS)", "triage",
			map[string]float64{"sm_active": 0.955, "sm_occupancy": 0.1, "tensor_active": 0.689, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0, "tensor_imma_active": 0.689},
			[]string{"fp64_unused"}, []string{"fp64_required", "tensor_idle", "low_occupancy"}},
		{"RTX 5090 FP8 GEMM (589 TFLOPS)", "triage",
			map[string]float64{"sm_active": 0.956, "sm_occupancy": 0.1, "tensor_active": 0.693, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0.693, "tensor_imma_active": 0},
			[]string{"fp64_unused"}, []string{"fp64_required", "tensor_idle", "low_occupancy"}},
		{"H100 LAMMPS KOKKOS DP: FP64 visible but light (#86)", "hpc",
			map[string]float64{"sm_active": 0.554, "sm_occupancy": 0.145, "dram_active": 0.013, "fp64_active": 0.029, "fp32_active": 0, "tensor_active": 0, "tensor_hmma_active": 0, "tensor_imma_active": 0},
			[]string{"low_occupancy"}, []string{"fp64_unmeasured", "fp64_unused", "fp64_required"}},
		{"RTX PRO 6000 FP64 DGEMM: no pipe sees it", "triage",
			map[string]float64{"sm_active": 0.9588, "sm_occupancy": 0.06, "tensor_active": 0, "dram_active": 0.007, "fp64_active": 0, "fp32_active": 0, "tensor_hmma_active": 0, "tensor_imma_active": 0},
			[]string{"fp64_unmeasured"}, []string{"fp64_unused", "tensor_idle", "low_occupancy"}},
		{"RTX PRO 6000 BF16 GEMM", "triage",
			map[string]float64{"sm_active": 0.9496, "sm_occupancy": 0.118, "tensor_active": 0.9311, "dram_active": 0.18, "fp64_active": 0, "tensor_hmma_active": 0.9311, "tensor_imma_active": 0},
			[]string{"fp64_unused"}, []string{"low_occupancy", "tensor_idle", "fp64_unmeasured"}},
		{"inference profile: no fp32_active, FP32 work is not 'unattributed'", "inference",
			map[string]float64{"sm_active": 0.81, "tensor_active": 0.01, "dram_active": 0.35, "fp16_active": 0},
			[]string{"tensor_idle"}, []string{"fp64_unmeasured"}},
		{"L40S FP64 DGEMM: fp64_active unsupported", "triage",
			map[string]float64{"sm_active": 0.9505, "sm_occupancy": 0.079, "tensor_active": 0, "dram_active": 0.0115, "fp32_active": 0},
			[]string{"fp64_unmeasured"}, []string{"fp64_unused", "tensor_idle", "low_occupancy"}},
		{"L40S BF16 GEMM: busy tensor cores, FP64 not measurable", "triage",
			map[string]float64{"sm_active": 0.9413, "sm_occupancy": 0.078, "tensor_active": 0.9195, "dram_active": 0.27},
			nil, []string{"fp64_unused", "fp64_unmeasured", "fp64_required", "low_occupancy", "tensor_idle"}},
		{"tensor busy without the imma/hmma split: FP64 could hide there", "triage",
			map[string]float64{"sm_active": 0.9, "sm_occupancy": 0.1, "tensor_active": 0.9, "fp64_active": 0},
			nil, []string{"fp64_unused", "fp64_required"}},
	}
	for _, c := range cases {
		s := summaryWith(c.profile, c.fields)
		s.analyze()
		got := "," + codes(s) + ","
		for _, w := range c.want {
			if !strings.Contains(got, ","+w+",") {
				t.Errorf("%s: missing %s in %s", c.name, w, got)
			}
		}
		for _, w := range c.notWant {
			if strings.Contains(got, ","+w+",") {
				t.Errorf("%s: unexpected %s in %s", c.name, w, got)
			}
		}
		if s.Verdict == "" {
			t.Errorf("%s: empty verdict", c.name)
		}
	}
}

func TestNoDCPIsNeutral(t *testing.T) {
	s := summaryWith("triage", map[string]float64{"power_w": 80, "gpu_util_pct": 100})
	s.DCP = false
	s.analyze()
	if c := codes(s); c != "no_dcp" {
		t.Fatalf("absent profiling fields must not read as idle; got %s", c)
	}
}

func TestPCIeBound(t *testing.T) {
	s := summaryWith("triage", map[string]float64{"sm_active": 0.1, "pcie_tx_bps": 4.1e10})
	s.PCIeLineRateGBs = 63
	s.analyze()
	if !strings.Contains(codes(s), "pcie_bound") {
		t.Fatalf("got %s", codes(s))
	}
	if s.Verdict != "underutilized (PCIe-bound)" {
		t.Fatalf("verdict %q", s.Verdict)
	}
}

func TestPerUnit(t *testing.T) {
	s := &Summary{WallSeconds: 3600, EnergyJoules: 7200, EnergyMethod: "counter", Work: 100, PricePerHour: 2}
	s.computePerUnit()
	if s.PerUnit.Seconds != 36 || s.PerUnit.Joules != 72 || s.PerUnit.Dollars != 0.02 {
		t.Fatalf("%+v", s.PerUnit)
	}
}

func TestPrimaryEntitiesPrefersWholeGPUs(t *testing.T) {
	s := &Summary{Entities: []EntitySummary{
		{Type: "GPU-I", ID: "0", Fields: map[string]stat{"sm_active": {N: 1, Mean: 0.2}}},
		{Type: "GPU", ID: "0", Fields: map[string]stat{"sm_active": {N: 1, Mean: 0.9}}},
	}}
	if v, _ := s.gpuMean("sm_active"); v != 0.9 {
		t.Fatalf("got %v", v)
	}
}

func TestInferLineRate(t *testing.T) {
	for inst, want := range map[string]float64{
		"g4dn.xlarge": 15.75, "g5g.xlarge": 15.75, // T4/T4G: Gen3 x16
		"g6e.2xlarge": 31.5, "g7e.4xlarge": 63, "": 63,
	} {
		if got := inferLineRate(inst); got != want {
			t.Errorf("%q: %v, want %v", inst, got, want)
		}
	}
}

func TestPCIeLinkRate(t *testing.T) {
	for _, c := range []struct {
		l    pcieLink
		want float64
		s    string
	}{
		{pcieLink{5, 16}, 63, "gen5 x16"},
		{pcieLink{4, 8}, 15.75, "gen4 x8"},
		{pcieLink{3, 16}, 15.75, "gen3 x16"},
		{pcieLink{6, 16}, 121, "gen6 x16"},
		{pcieLink{7, 16}, 0, "gen7 x16"},
	} {
		if c.l.GBs() != c.want || c.l.String() != c.s {
			t.Errorf("%+v: %v %q, want %v %q", c.l, c.l.GBs(), c.l.String(), c.want, c.s)
		}
	}
	// Several GPUs: the slowest valid link; N/A rows and MIG rows are skipped.
	nan := math.NaN()
	rows := []row{
		{EntType: "GPU", EntID: "0", Vals: []float64{5, 16}},
		{EntType: "GPU", EntID: "1", Vals: []float64{4, 8}},
		{EntType: "GPU", EntID: "2", Vals: []float64{nan, nan}},
		{EntType: "GPU-I", EntID: "0", Vals: []float64{1, 1}},
	}
	if l, saw := slowestLink(rows); !saw || l != (pcieLink{4, 8}) {
		t.Fatalf("slowest %+v (saw GPU %v)", l, saw)
	}
	if l, saw := slowestLink(rows[2:]); !saw || l.Gen != 0 {
		t.Fatalf("N/A only: %+v", l)
	}
}

// FuzzParseDmonLine checks that no dmon line, however malformed, panics the
// parser or yields a row whose value count differs from the fields requested.
func FuzzParseDmonLine(f *testing.F) {
	for _, s := range []string{
		"GPU 0     0.812    0.401    N/A",
		"GPU-I 3   0.1 0.2 0.3",
		"GPU-CI 1  1e10 -0 +Inf",
		"#Entity   SMACT  SMOCC",
		"ID",
		"",
		"Error: unable to connect",
	} {
		f.Add(s, 3)
	}
	f.Fuzz(func(t *testing.T, line string, n int) {
		if n < 0 || n > 64 {
			return
		}
		r, ok := parseDmonLine(line, n)
		if ok && len(r.Vals) != n {
			t.Fatalf("%q: %d values for %d fields", line, len(r.Vals), n)
		}
	})
}

func TestProcStateParses(t *testing.T) {
	if _, err := os.Stat("/proc/self/stat"); err != nil {
		t.Skip("no /proc on this OS")
	}
	cmd := exec.Command("sleep", "5")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cmd.Process.Kill(); _ = cmd.Wait() }()
	time.Sleep(200 * time.Millisecond)
	got := procState(cmd)
	if !strings.HasPrefix(got, " (state S, wchan ") {
		t.Fatalf("%q", got)
	}
}

func TestExitReasonHints(t *testing.T) {
	err := exec.Command("sh", "-c", "exit 235").Run()
	got := exitReason(err, "Error getting values information. Return -21: Host engine connection invalid/disconnected\n")
	if !strings.Contains(got, "exit status 235") || !strings.Contains(got, "Return -21") || !strings.Contains(got, "host engine went away") {
		t.Fatalf("%q", got)
	}
	if got := exitReason(exec.Command("sh", "-c", "exit 3").Run(), ""); strings.Contains(got, "[") {
		t.Fatalf("unknown status got a hint: %q", got)
	}
}

// TestLookupGPU matches the names NVML/DCGM report, as captured or as
// documented in NVIDIA's driver name table (#93), to the arithmetic table.
func TestLookupGPU(t *testing.T) {
	cases := []struct {
		name, row    string
		ratio, scale float64
	}{
		{"NVIDIA H100 80GB HBM3", "H100 SXM", 2, 1},
		{"NVIDIA H100 PCIe", "H100 PCIe", 2, 1},
		{"NVIDIA H100 NVL", "H100 NVL", 2, 1},
		{"NVIDIA H200", "H200 SXM", 2, 1},
		{"NVIDIA H200 NVL", "H200 NVL", 2, 1},
		{"NVIDIA GH200 480GB", "GH200", 2, 1},
		{"NVIDIA A100-SXM4-40GB", "A100 40GB", 2, 1},
		{"NVIDIA A100-SXM4-80GB", "A100 80GB", 2, 1},
		{"NVIDIA A100 80GB PCIe", "A100 80GB", 2, 1},
		{"NVIDIA A100-PCIE-40GB", "A100 40GB", 2, 1},
		{"NVIDIA A30", "A30", 2, 1},
		{"Tesla V100-SXM2-32GB", "V100 SXM2", 2, 1},
		{"Tesla V100-PCIE-16GB", "V100 PCIe", 2, 1},
		{"Tesla V100S-PCIE-32GB", "V100S PCIe", 2, 1},
		{"NVIDIA B200", "B200", 2, 1},
		{"NVIDIA GB200", "GB200", 2, 1},
		{"NVIDIA B300 SXM6 AC", "B300", 64, 0},
		{"NVIDIA GB300-252", "GB300", 64, 0},
		{"NVIDIA VR NVL72", "Rubin", 4, 0},
		{"NVIDIA H800", "H800", 64, 0},
		{"Tesla T4", "T4", 32, 32},
		{"NVIDIA T4G", "T4G", 32, 32},
		{"NVIDIA TITAN RTX", "TITAN RTX", 32, 32},
		{"NVIDIA A10G", "A10G", 64, 64},
		{"NVIDIA A10", "A10", 64, 64},
		{"NVIDIA L4", "L4", 64, 64},
		{"NVIDIA L4-3Q", "L4", 64, 64},
		{"NVIDIA L40S", "L40S", 64, 64},
		{"NVIDIA L40", "L40", 64, 64},
		{"NVIDIA RTX 6000 Ada Generation", "RTX 6000 Ada", 64, 64},
		{"NVIDIA RTX A6000", "RTX A6000", 64, 64},
		{"NVIDIA RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000 Blackwell Server", 64, 64},
		{"NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb", "RTX PRO 6000 Blackwell Server", 64, 64},
		{"NVIDIA RTX PRO 4500 Blackwell Server Edition", "RTX PRO 4500 Blackwell Server", 64, 64},
		{"NVIDIA GeForce RTX 5090", "GeForce RTX 5090", 64, 64},
		{"NVIDIA GeForce RTX 5080", "GeForce RTX 50 (Blackwell)", 64, 64},
		{"NVIDIA GeForce RTX 2080 Ti", "GeForce RTX 20 (Turing)", 32, 32},
		{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "RTX PRO 6000 Blackwell Workstation", 64, 64},
		{"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "RTX PRO 6000 Blackwell Max-Q", 64, 64},
		{"NVIDIA RTX PRO 5000 72GB Blackwell", "RTX PRO 5000 Blackwell", 64, 64},
		{"NVIDIA RTX PRO 4500 Blackwell", "RTX PRO 4500 Blackwell", 64, 64},
		{"NVIDIA RTX PRO 4000 Blackwell SFF Edition", "RTX PRO 4000 Blackwell", 64, 64},
		{"Quadro RTX 8000", "Quadro RTX 8000", 32, 32},
		{"NVIDIA A16", "A16 (per GPU)", 64, 64},
		{"NVIDIA RTX 4500 Ada Generation", "RTX Ada", 64, 64},
		{"NVIDIA GeForce GTX 1660 SUPER", "GeForce RTX 20 (Turing)", 32, 32},
		{"NVIDIA GeForce RTX 4090", "GeForce RTX 4090", 64, 64},
	}
	for _, c := range cases {
		g, ok := lookupGPU(c.name)
		if !ok || g.name != c.row || g.ratio != c.ratio || g.scale != c.scale {
			t.Errorf("%s: %+v %v, want %s 1:%g scale %g", c.name, g, ok, c.row, c.ratio, c.scale)
		}
	}
	for _, n := range []string{"NVIDIA Graphics Device", "NVIDIA H100L-94C", "NVIDIA B100", "Quadro P4000"} {
		if g, ok := lookupGPU(n); ok {
			t.Errorf("%s matched %s", n, g.name)
		}
	}
}

// TestGPUTableConsistent: the published rates agree with the ratio and scale
// they carry, so a typo in a row shows up.
func TestGPUTableConsistent(t *testing.T) {
	for _, g := range gpuTable {
		if len(g.keys) == 0 || g.ratio == 0 || g.basis == "" {
			t.Errorf("%s: keys, ratio and basis are required", g.name)
		}
		if (g.scale == 0) != (g.basis == basisNone) {
			t.Errorf("%s: scale %g with basis %q", g.name, g.scale, g.basis)
		}
		// On every chip measured, fp64_active is a share of a full-rate
		// pipe, so the scale is the ratio (1 on FP64-class parts).
		if g.scale > 0 && g.scale != g.ratio && !(g.ratio == 2 && g.scale == 1) {
			t.Errorf("%s: scale %g for ratio 1:%g", g.name, g.scale, g.ratio)
		}
		if g.fp32 == 0 {
			continue
		}
		if g.src == "" || g.fp64 == 0 || g.memGB == 0 {
			t.Errorf("%s: rated rows need src, fp64 and memory", g.name)
		}
		// Datasheet figures are rounded: B300's 75/1.2 is 62.5 for 1:64.
		if r := g.fp32 / g.fp64; math.Abs(r-g.ratio)/g.ratio > 0.05 {
			t.Errorf("%s: FP32/FP64 = %.1f, ratio 1:%g", g.name, r, g.ratio)
		}
		if g.fp64T != 0 && g.fp64T < g.fp64 {
			t.Errorf("%s: FP64 tensor %g below vector %g", g.name, g.fp64T, g.fp64)
		}
	}
}

// TestReadmeGPUTable: README.md carries the table tach prints, so the two
// cannot drift.
func TestReadmeGPUTable(t *testing.T) {
	b, err := os.ReadFile("README.md")
	if err != nil {
		t.Fatal(err)
	}
	const begin, end = "<!-- gpu-table:begin (generated: go test -run TestReadmeGPUTable -update) -->\n", "<!-- gpu-table:end -->"
	r := string(b)
	i, j := strings.Index(r, begin), strings.Index(r, end)
	if i < 0 || j < i {
		t.Fatal("README.md has no gpu-table markers")
	}
	var w strings.Builder
	if err := writeGPUTable(&w); err != nil {
		t.Fatal(err)
	}
	if got := r[i+len(begin) : j]; got != w.String() {
		if *update {
			if err := os.WriteFile("README.md", []byte(r[:i+len(begin)]+w.String()+r[j:]), 0o644); err != nil {
				t.Fatal(err)
			}
			return
		}
		t.Errorf("README.md GPU table is stale; run go test -run TestReadmeGPUTable -update")
	}
}

func TestDiscoveryNameParses(t *testing.T) {
	// From `dcgmi discovery -l`, DCGM 4.7.1, RTX 5090.
	line := "| 0      | Name: NVIDIA GeForce RTX 5090                                        |"
	m := discoveryName.FindStringSubmatch(line)
	if m == nil || m[1] != "0" || m[2] != "NVIDIA GeForce RTX 5090" {
		t.Fatalf("%q", m)
	}
}
