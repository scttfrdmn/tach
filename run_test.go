// Copyright 2026 Scott Friedman
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// Integration tests: tach runs against testdata/mock-dcgmi.
//
// Runs that end normally call cmdRun in-process, so they count toward
// coverage. Paths that end in os.Exit (flag errors, a missing dcgmi) and the
// commands that print to stdout re-exec this test binary as tach.

// sharedMock is one wrapper script around testdata/mock-dcgmi, written before
// any test runs. Each test points tach at a symlink to it in its own
// directory, next to an "env" file the wrapper sources.
//
// Tests must not write executables while others run: a process forked by a
// parallel test can inherit the still-open write descriptor, and exec of the
// new script then fails with ETXTBSY ("text file busy"). That surfaced as an
// intermittent dcp:false — the profiling probe failed, the device probe
// succeeded.
var sharedMock string

func TestMain(m *testing.M) {
	if os.Getenv("TACH_TEST_MAIN") == "1" {
		main()
		os.Exit(0)
	}
	dir, err := os.MkdirTemp("", "tach-mock")
	if err != nil {
		panic(err)
	}
	mock, err := filepath.Abs("testdata/mock-dcgmi")
	if err != nil {
		panic(err)
	}
	sharedMock = filepath.Join(dir, "dcgmi")
	script := "#!/bin/sh\n. \"$(dirname \"$0\")/env\"\nexec " + fmt.Sprintf("%q", mock) + " \"$@\"\n"
	if err := os.WriteFile(sharedMock, []byte(script), 0o755); err != nil {
		panic(err)
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// mockDcgmi returns a per-test dcgmi path: a symlink to sharedMock beside an
// env file holding the mock's settings and the test's own energy counter
// state. Parallel tests cannot share process environment.
func mockDcgmi(t *testing.T, env ...string) string {
	t.Helper()
	dir := t.TempDir()
	var b strings.Builder
	fmt.Fprintf(&b, "MOCK_ENERGY=%q; export MOCK_ENERGY\n", filepath.Join(dir, "energy"))
	for _, kv := range env {
		k, v, _ := strings.Cut(kv, "=")
		fmt.Fprintf(&b, "%s=%q; export %s\n", k, v, k)
	}
	if err := os.WriteFile(filepath.Join(dir, "env"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "dcgmi")
	if err := os.Symlink(sharedMock, path); err != nil {
		t.Fatal(err)
	}
	return path
}

type runResult struct {
	code    int
	sum     *Summary
	header  []string
	rows    [][]string
	csvPath string
}

// runTach runs `tach --dcgmi <mock> --no-imds --csv <tmp> <args...>` in-process.
// args must include `-- <command>`.
func runTach(t *testing.T, mockEnv []string, args ...string) runResult {
	t.Helper()
	csvPath := filepath.Join(t.TempDir(), "run.csv")
	argv := append([]string{"--dcgmi", mockDcgmi(t, mockEnv...), "--no-imds", "--csv", csvPath}, args...)
	code := cmdRun(argv)
	sum, err := readSummary(csvPath + ".summary.json")
	if err != nil {
		t.Fatalf("summary: %v", err)
	}
	f, err := os.Open(csvPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatalf("csv: %v", err)
	}
	if len(recs) == 0 {
		t.Fatal("csv has no header")
	}
	return runResult{code: code, sum: sum, header: recs[0], rows: recs[1:], csvPath: csvPath}
}

// execTach re-execs the test binary as tach and returns exit code, stdout and
// stderr.
func execTach(t *testing.T, args ...string) (int, string, string) {
	t.Helper()
	cmd := exec.Command(os.Args[0], args...)
	cmd.Env = append(os.Environ(), "TACH_TEST_MAIN=1")
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	err := cmd.Run()
	code := 0
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		code = ee.ExitCode()
	} else if err != nil {
		t.Fatal(err)
	}
	return code, out.String(), errb.String()
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func entity(t *testing.T, s *Summary, typ, id string) EntitySummary {
	t.Helper()
	for _, e := range s.Entities {
		if e.Type == typ && e.ID == id {
			return e
		}
	}
	t.Fatalf("no entity %s %s in %+v", typ, id, s.Entities)
	return EntitySummary{}
}

func hasCode(s *Summary, code string) bool {
	for _, f := range s.Findings {
		if f.Code == code {
			return true
		}
	}
	return false
}

func TestRunFP64Scenario(t *testing.T) {
	t.Parallel()
	r := runTach(t, nil, "--interval", "200ms", "--work", "10", "--unit", "ns", "--price-per-hour", "2", "--label", "fp64", "--", "sleep", "2")
	s := r.sum
	if r.code != 0 || s.ExitCode != 0 {
		t.Fatalf("exit %d / %d", r.code, s.ExitCode)
	}
	if !s.DCP || s.Profile != "triage" || s.IntervalMs != 200 || s.Label != "fp64" {
		t.Fatalf("run metadata: %+v", s)
	}
	if s.TachVersion != version || strings.Join(s.Command, " ") != "sleep 2" {
		t.Fatalf("version %q command %q", s.TachVersion, s.Command)
	}
	if s.WallSeconds < 2 || s.WallSeconds > 8 {
		t.Fatalf("wall %v", s.WallSeconds)
	}

	// The mock prints constants, so every statistic is exact.
	g := entity(t, s, "GPU", "0")
	want := map[string]float64{"sm_active": 0.85, "sm_occupancy": 0.40, "tensor_active": 0.02, "dram_active": 0.30,
		"fp64_active": 0.20, "fp32_active": 0.50, "tensor_imma_active": 0, "tensor_hmma_active": 0.02, "power_w": 250.5, "sm_clock_mhz": 2100, "fb_used_mib": 6000, "fb_total_mib": 46068,
		"gpu_util_pct": 100, "gpu_temp_c": 55}
	if len(g.Fields) != len(want) {
		t.Fatalf("fields %v", g.Fields)
	}
	for name, v := range want {
		st := g.Fields[name]
		// Like real DCGM, the mock's first row is N/A for profiling fields.
		wantMissing := 0
		if strings.HasSuffix(name, "_active") || name == "sm_occupancy" { // incl. tensor_*_active
			wantMissing = 1
		}
		if st.N < 3 || st.Missing != wantMissing || !near(st.Mean, v, 1e-9) || st.Min != v || st.Max != v || st.P95 != v {
			t.Errorf("%s: %+v, want %v with %d missing", name, st, v, wantMissing)
		}
	}
	if g.Samples < 3 {
		t.Fatalf("only %d samples at 200ms over %.1fs", g.Samples, s.WallSeconds)
	}

	// Energy counter: the mock adds 500000 mJ between the two reads.
	if s.EnergyMethod != "counter" || s.EnergyJoules != 500 {
		t.Fatalf("energy %v %s", s.EnergyJoules, s.EnergyMethod)
	}
	pu := s.PerUnit
	if pu == nil || !near(pu.Seconds, s.WallSeconds/10, 1e-12) || pu.Joules != 50 || !near(pu.Dollars, 2*s.WallSeconds/3600/10, 1e-15) {
		t.Fatalf("per unit %+v (wall %v)", pu, s.WallSeconds)
	}

	if !hasCode(s, "fp64_required") || !hasCode(s, "memory_headroom") || hasCode(s, "starved") || hasCode(s, "tensor_idle") {
		t.Fatalf("findings %+v", s.Findings)
	}
	if s.Verdict != "FP64-bound hardware choice; oversized memory" {
		t.Fatalf("verdict %q", s.Verdict)
	}

	wantHdr := "timestamp,elapsed_s,entity_type,entity_id,sm_active,sm_occupancy,tensor_active,dram_active,fp64_active,fp32_active,tensor_imma_active,tensor_hmma_active,power_w,sm_clock_mhz,fb_used_mib,fb_total_mib,gpu_util_pct,gpu_temp_c"
	if got := strings.Join(r.header, ","); got != wantHdr {
		t.Fatalf("csv header\n got %s\nwant %s", got, wantHdr)
	}
	if len(r.rows) != g.Samples {
		t.Fatalf("%d csv rows, %d samples", len(r.rows), g.Samples)
	}
	for i, row := range r.rows {
		// The first row's profiling cells are blank (N/A), not zero.
		wantSM := "0.85"
		if i == 0 {
			wantSM = ""
		}
		if len(row) != len(r.header) || row[2] != "GPU" || row[3] != "0" || row[4] != wantSM || row[12] != "250.5" {
			t.Fatalf("csv row %d: %v", i, row)
		}
	}
}

func TestRunStarvedPCIe(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_SCENARIO=starved"}, "--pcie", "--interval", "200ms", "--instance", "g7e.4xlarge", "--", "sleep", "1.1")
	s := r.sum
	if s.IntervalMs != 1000 {
		t.Fatalf("--pcie must raise the interval to 1s, got %dms", s.IntervalMs)
	}
	if s.InstanceType != "g7e.4xlarge" || s.PCIeLineRateGBs != 63 || s.PCIeLink != "gen5 x16" || s.PCIeLineRateSource != "dcgm-link" {
		t.Fatalf("instance %q line rate %v link %q source %q", s.InstanceType, s.PCIeLineRateGBs, s.PCIeLink, s.PCIeLineRateSource)
	}
	if !strings.Contains(strings.Join(r.header, ","), "tensor_hmma_active,pcie_tx_bps,pcie_rx_bps,power_w") {
		t.Fatalf("header %v", r.header)
	}
	if tx := entity(t, s, "GPU", "0").Fields["pcie_tx_bps"]; tx.Mean != 4.1e10 {
		t.Fatalf("pcie_tx_bps %+v", tx)
	}
	// p95 4.1e10 B/s is 65% of 63 GB/s.
	if !hasCode(s, "starved") || !hasCode(s, "pcie_bound") {
		t.Fatalf("findings %+v", s.Findings)
	}
}

// TestRunPCIeLineRateSource covers the line-rate order (#47): the flag, then
// the link DCGM reports (max gen x current width), then the instance table.
func TestRunPCIeLineRateSource(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name   string
		env    []string
		args   []string
		rate   float64
		link   string
		source string
	}{
		// The L40S on g6e.xlarge: Gen4 x8, not the family's Gen4 x16.
		{"g6e.xlarge link", []string{"MOCK_PCIE_LINK=4,8"}, []string{"--instance", "g6e.xlarge"}, 15.75, "gen4 x8", "dcgm-link"},
		{"flag", []string{"MOCK_PCIE_LINK=4,8"}, []string{"--pcie-linerate", "20"}, 20, "", "flag"},
		{"link N/A", []string{"MOCK_PCIE_LINK=na"}, []string{"--instance", "g6e.xlarge"}, 31.5, "", "instance-table"},
		{"link unsupported", []string{"MOCK_UNSUPPORTED=235"}, []string{"--instance", "g4dn.xlarge"}, 15.75, "", "instance-table"},
		// MIG instances only: the link is read from the parent GPU.
		{"MIG instances", []string{"MOCK_MIG=1", "MOCK_PCIE_LINK=4,8"}, []string{"--entities", "i:0,i:1"}, 15.75, "gen4 x8", "dcgm-link"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			args := append(append([]string{"--pcie"}, c.args...), "--", "true")
			s := runTach(t, c.env, args...).sum
			if s.PCIeLineRateGBs != c.rate || s.PCIeLink != c.link || s.PCIeLineRateSource != c.source {
				t.Fatalf("line rate %v link %q source %q, want %v %q %q", s.PCIeLineRateGBs, s.PCIeLink, s.PCIeLineRateSource, c.rate, c.link, c.source)
			}
		})
	}
	// Without --pcie there is no line rate to record.
	if s := runTach(t, nil, "--", "true").sum; s.PCIeLineRateGBs != 0 || s.PCIeLink != "" || s.PCIeLineRateSource != "" {
		t.Fatalf("no --pcie: line rate %v link %q source %q", s.PCIeLineRateGBs, s.PCIeLink, s.PCIeLineRateSource)
	}
}

func TestRunTensorIdle(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_SCENARIO=ai_fp32"}, "--", "sleep", "1.1").sum
	if !hasCode(s, "tensor_idle") || !hasCode(s, "fp64_unused") || hasCode(s, "fp64_required") {
		t.Fatalf("findings %+v", s.Findings)
	}
}

func TestRunHPCProfileFields(t *testing.T) {
	t.Parallel()
	r := runTach(t, nil, "--profile", "hpc", "--", "sleep", "1.1")
	if got := strings.Join(r.header[4:9], ","); got != "sm_active,sm_occupancy,dram_active,fp64_active,fp32_active" {
		t.Fatalf("hpc profile columns %s", got)
	}
	if r.sum.Profile != "hpc" || hasCode(r.sum, "tensor_idle") {
		t.Fatalf("%+v", r.sum)
	}
}

func TestRunNoProfilingFallback(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_NOPROF=1"}, "--", "sleep", "1.1")
	s := r.sum
	if s.DCP {
		t.Fatal("dcp should be false")
	}
	for _, h := range r.header {
		if strings.HasSuffix(h, "_active") || h == "sm_occupancy" {
			t.Fatalf("profiling column %s in fallback CSV", h)
		}
	}
	if _, ok := entity(t, s, "GPU", "0").Fields["power_w"]; !ok {
		t.Fatal("device fields missing in fallback")
	}
	// Absent profiling must not read as an idle GPU.
	if !hasCode(s, "no_dcp") || hasCode(s, "starved") {
		t.Fatalf("findings %+v", s.Findings)
	}
	if !strings.HasPrefix(s.Verdict, "oversized memory") || !strings.Contains(s.Verdict, "device-level only") {
		t.Fatalf("verdict %q", s.Verdict)
	}
}

func TestRunEnergyFallsBackToPowerIntegral(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_NOENERGY=1"}, "--interval", "200ms", "--", "sleep", "1.1")
	s := r.sum
	if s.EnergyMethod != "power-integral" {
		t.Fatalf("method %q", s.EnergyMethod)
	}
	// Constant 250.5 W over the sampled span.
	var first, last float64
	if _, err := fmt.Sscan(r.rows[0][1], &first); err != nil {
		t.Fatal(err)
	}
	if _, err := fmt.Sscan(r.rows[len(r.rows)-1][1], &last); err != nil {
		t.Fatal(err)
	}
	if want := 250.5 * (last - first); want <= 0 || !near(s.EnergyJoules, want, 0.01*want) {
		t.Fatalf("energy %v J, want ≈ %v (span %v s)", s.EnergyJoules, want, last-first)
	}
}

func entityOrder(s *Summary) string {
	var order []string
	for _, e := range s.Entities {
		order = append(order, e.Type+" "+e.ID)
	}
	return strings.Join(order, ",")
}

// TestRunMIGEntities measures MIG instances only, as `--entities i:0,i:1` does
// on real hardware (#14): GPU-I rows only, and energy from the parent GPU
// (#48), read once, not summed over the instances that repeat its counter.
func TestRunMIGEntities(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_MIG=1"}, "--entities", "i:0,i:1", "--", "sleep", "1.1")
	s := r.sum
	if got := entityOrder(s); got != "GPU-I 0,GPU-I 1" {
		t.Fatalf("entity order %v", got)
	}
	if st := entity(t, s, "GPU-I", "1").Fields["sm_active"]; st.N == 0 || st.Mean != 0.85 {
		t.Fatalf("per-instance sm_active %+v", st)
	}
	if s.EnergyMethod != "counter" || s.EnergyJoules != 500 || !strings.Contains(s.EnergyNote, "hosting them") {
		t.Fatalf("energy %v %s %q", s.EnergyJoules, s.EnergyMethod, s.EnergyNote)
	}
	n := 0
	for _, row := range r.rows {
		if row[2] == "GPU-I" {
			n++
		}
	}
	if n == 0 {
		t.Fatal("no GPU-I rows in CSV")
	}
}

func TestRunExitCodePassthrough(t *testing.T) {
	t.Parallel()
	r := runTach(t, nil, "--", "sh", "-c", "exit 3")
	if r.code != 3 || r.sum.ExitCode != 3 {
		t.Fatalf("exit %d / summary %d", r.code, r.sum.ExitCode)
	}
}

func TestRunFlagErrors(t *testing.T) {
	t.Parallel()
	mock := mockDcgmi(t)
	dir := t.TempDir()
	cases := []struct {
		name string
		args []string
		code int
		msg  string
	}{
		{"no command", []string{"--dcgmi", mock}, 2, "usage:"},
		{"interval too short", []string{"--dcgmi", mock, "--interval", "50ms", "--", "true"}, 1, "at least 100ms"},
		{"unknown profile", []string{"--dcgmi", mock, "--profile", "cfd", "--", "true"}, 1, "unknown profile"},
		{"missing dcgmi", []string{"--dcgmi", filepath.Join(dir, "nope"), "--", "true"}, 1, "is DCGM installed?"},
		{"command not found", []string{"--dcgmi", mock, "--no-imds", "--csv", filepath.Join(dir, "x.csv"), "--", filepath.Join(dir, "no-such-cmd")}, 1, "start "},
	}
	for _, c := range cases {
		code, _, stderr := execTach(t, c.args...)
		if code != c.code || !strings.Contains(stderr, c.msg) {
			t.Errorf("%s: exit %d (want %d), stderr %q", c.name, code, c.code, stderr)
		}
	}
}

func TestVersionCommand(t *testing.T) {
	t.Parallel()
	code, out, _ := execTach(t, "version")
	if code != 0 || !strings.HasPrefix(out, "tach "+version+" (commit ") {
		t.Fatalf("exit %d, %q", code, out)
	}
}

func TestAnnotateThenReport(t *testing.T) {
	t.Parallel()
	a := runTach(t, nil, "--label", "a", "--", "sleep", "1.1")
	b := runTach(t, []string{"MOCK_SCENARIO=ai_fp32"}, "--label", "b", "--", "sleep", "1.1")
	pa, pb := a.csvPath+".summary.json", b.csvPath+".summary.json"

	if code := cmdAnnotate([]string{"--work", "5", "--unit", "ns", "--price-per-hour", "3", pa}); code != 0 {
		t.Fatalf("annotate exit %d", code)
	}
	if code := cmdAnnotate([]string{"--work", "5", "--unit", "ns", "--price-per-hour", "300", "--label", "b2", pb}); code != 0 {
		t.Fatalf("annotate exit %d", code)
	}
	sa, err := readSummary(pa)
	if err != nil {
		t.Fatal(err)
	}
	if sa.Work != 5 || sa.Unit != "ns" || sa.PricePerHour != 3 || sa.Label != "a" || sa.PerUnit == nil ||
		!near(sa.PerUnit.Dollars, 3*sa.WallSeconds/3600/5, 1e-15) || sa.PerUnit.Joules != 100 {
		t.Fatalf("annotated %+v / %+v", sa, sa.PerUnit)
	}
	// Findings survive annotation unchanged.
	if !hasCode(sa, "fp64_required") {
		t.Fatalf("findings lost: %+v", sa.Findings)
	}

	code, out, stderr := execTach(t, "report", pb, pa)
	if code != 0 {
		t.Fatalf("report exit %d: %s", code, stderr)
	}
	lines := strings.Split(out, "\n")
	if lines[0] != "| run | instance | wall s | s/ns | $/ns | J/ns | SM active | tensor | FP64 | DRAM | peak mem GiB | verdict |" {
		t.Fatalf("report header %q", lines[0])
	}
	// Both runs are priced, so the cheaper one ($3/h) sorts first.
	if !strings.HasPrefix(lines[2], "| a |") || !strings.HasPrefix(lines[3], "| b2 |") {
		t.Fatalf("report order:\n%s", out)
	}
	if !strings.Contains(out, "Findings (heuristic") {
		t.Fatalf("no findings section:\n%s", out)
	}

	code, out, _ = execTach(t, "report", "--format", "csv", pa, pb)
	recs, err := csv.NewReader(strings.NewReader(out)).ReadAll()
	if code != 0 || err != nil || len(recs) != 3 || recs[1][0] != "a" {
		t.Fatalf("csv report exit %d err %v: %q", code, err, out)
	}
	if last := len(recs[0]) - 1; recs[0][last] != "findings" || !strings.Contains(";"+recs[1][last]+";", ";fp64_required;") {
		t.Fatalf("csv findings column: header %q, run a %q", recs[0][last], recs[1][last])
	}

	if code, _, _ := execTach(t, "report"); code != 2 {
		t.Fatalf("report without files: exit %d", code)
	}
	if code, _, stderr := execTach(t, "report", "--format", "xml", pa); code != 1 || !strings.Contains(stderr, "unknown format") {
		t.Fatalf("bad format: exit %d %q", code, stderr)
	}
}

func TestRunDcgmiUnusable(t *testing.T) {
	t.Parallel()
	csvPath := filepath.Join(t.TempDir(), "run.csv")
	code, _, stderr := execTach(t, "--dcgmi", mockDcgmi(t, "MOCK_FAIL=1"), "--no-imds", "--csv", csvPath, "--", "true")
	if code != 1 {
		t.Fatalf("exit %d, want 1", code)
	}
	for _, want := range []string{"cannot read the GPUs", "unable to establish a connection", "nv-hostengine"} {
		if !strings.Contains(stderr, want) {
			t.Errorf("stderr lacks %q:\n%s", want, stderr)
		}
	}
	// It stops before the command starts: no CSV, no summary.
	if _, err := os.Stat(csvPath); !os.IsNotExist(err) {
		t.Fatalf("CSV written for a run that measured nothing: %v", err)
	}
}

func TestRunProfilingProbeErrorFallsBack(t *testing.T) {
	t.Parallel()
	// dcgmi answers device fields but errors on profiling ones: device-only, not fatal.
	r := runTach(t, []string{"MOCK_PROF_ERROR=1"}, "--", "sleep", "1.1")
	if r.code != 0 || r.sum.DCP || !hasCode(r.sum, "no_dcp") || len(r.sum.Entities) != 1 {
		t.Fatalf("exit %d dcp %v findings %+v", r.code, r.sum.DCP, r.sum.Findings)
	}
}

func TestRunNoSamplesIsFlagged(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_FAIL_STREAM=1"}, "--", "sleep", "1.1")
	s := r.sum
	if r.code != 0 || len(s.Entities) != 0 || len(r.rows) != 0 {
		t.Fatalf("exit %d, %d entities, %d rows", r.code, len(s.Entities), len(r.rows))
	}
	if !hasCode(s, "no_samples") || !strings.HasPrefix(s.Verdict, "no data") {
		t.Fatalf("findings %+v verdict %q", s.Findings, s.Verdict)
	}
	// The sampling gap (with the restart count) and the no-samples note both
	// carry dmon's error.
	if n := len(s.Notes); n == 0 || !strings.Contains(s.Notes[n-1], "no samples recorded") || !strings.Contains(s.Notes[n-1], "host engine connection lost") {
		t.Fatalf("notes %q", s.Notes)
	}
}

func TestRunSignalledChildExitCode(t *testing.T) {
	t.Parallel()
	r := runTach(t, nil, "--", "sh", "-c", "kill -TERM $$")
	if r.code != 143 || r.sum.ExitCode != 143 {
		t.Fatalf("exit %d / summary %d, want 143 (128+SIGTERM)", r.code, r.sum.ExitCode)
	}
}

func TestReportRefusesMixedUnits(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	write := func(name, unit string) string {
		p := filepath.Join(dir, name+".summary.json")
		s := &Summary{Label: name, WallSeconds: 100, Work: 10, Unit: unit}
		s.computePerUnit()
		if err := writeSummary(p, s); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ns, ns2, samples := write("a", "ns"), write("b", "ns"), write("c", "samples")
	noWork := filepath.Join(dir, "d.summary.json")
	if err := writeSummary(noWork, &Summary{Label: "d", WallSeconds: 5, Unit: "frames"}); err != nil {
		t.Fatal(err)
	}

	code, _, stderr := execTach(t, "report", ns, samples)
	if code != 1 || !strings.Contains(stderr, `different units ("ns", "samples")`) {
		t.Fatalf("mixed units: exit %d, %q", code, stderr)
	}
	// Same unit, plus a run with no per-unit figures (its unit is not compared).
	if code, out, stderr := execTach(t, "report", ns, ns2, noWork); code != 0 || !strings.Contains(out, "| s/ns |") {
		t.Fatalf("same units: exit %d %q %q", code, out, stderr)
	}
}

// TestCtrlCKeepsSampling sends SIGINT to tach's whole process group, as a
// terminal Ctrl-C does. The command takes 2 s to shut down; dmon, in its own
// group, must keep sampling through that.
func TestCtrlCKeepsSampling(t *testing.T) {
	t.Parallel()
	csvPath := filepath.Join(t.TempDir(), "run.csv")
	cmd := exec.Command(os.Args[0], "--dcgmi", mockDcgmi(t), "--no-imds", "--interval", "200ms", "--csv", csvPath,
		"--", "sh", "-c", `trap 'sleep 2; exit 0' INT; sleep 10 & wait`)
	cmd.Env = append(os.Environ(), "TACH_TEST_MAIN=1")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	time.Sleep(2 * time.Second)
	sigAt := time.Now()
	if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGINT); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("tach: %v", err)
	}
	s, err := readSummary(csvPath + ".summary.json")
	if err != nil {
		t.Fatal(err)
	}
	if d := time.Since(sigAt); d < 1500*time.Millisecond {
		t.Fatalf("tach exited %v after SIGINT; the command's 2 s shutdown did not run", d)
	}
	// Sampling must cover the shutdown: the last row lands at the end of the
	// run, not at the signal.
	b, err := os.ReadFile(csvPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	last := strings.Split(lines[len(lines)-1], ",")
	var lastElapsed float64
	if _, err := fmt.Sscan(last[1], &lastElapsed); err != nil {
		t.Fatal(err)
	}
	// Relative, not absolute: startup probes shift when the command starts,
	// so wall time after the signal is the only stable quantity.
	if lastElapsed < s.WallSeconds-0.5 {
		t.Fatalf("sampling stopped at %.1fs of a %.1fs run (SIGINT at ~2s): dmon died with the Ctrl-C", lastElapsed, s.WallSeconds)
	}
}

// TestRunDropsUnsupportedField reproduces the L40S: DCGM rejects the whole
// watch set because fp64_active is unsupported. tach must drop that field
// and record everything else.
func TestRunDropsUnsupportedField(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_UNSUPPORTED=1006"}, "--", "sleep", "1.1")
	s := r.sum
	if r.code != 0 || !s.DCP || strings.Join(s.UnsupportedFields, ",") != "fp64_active" {
		t.Fatalf("exit %d dcp %v unsupported %v", r.code, s.DCP, s.UnsupportedFields)
	}
	for _, h := range r.header {
		if h == "fp64_active" {
			t.Fatal("unsupported field still in CSV header")
		}
	}
	g := entity(t, s, "GPU", "0")
	if _, ok := g.Fields["fp64_active"]; ok || g.Fields["sm_active"].N == 0 || len(r.rows) == 0 {
		t.Fatalf("fields %v, %d rows", g.Fields, len(r.rows))
	}
	if hasCode(s, "fp64_required") || hasCode(s, "fp64_unused") || hasCode(s, "no_samples") {
		t.Fatalf("findings %+v", s.Findings)
	}
	if len(s.Notes) != 1 || !strings.Contains(s.Notes[0], "fp64_active") {
		t.Fatalf("notes %q", s.Notes)
	}
}

// TestRunMIGWholeGPUAndInstances: with no --entities in MIG mode, dcgmi gives
// the GPU and its instances; energy comes from the GPU row directly.
func TestRunMIGWholeGPUAndInstances(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_MIG=1"}, "--", "sleep", "1.1").sum
	if got := entityOrder(s); got != "GPU 0,GPU-I 0,GPU-I 1" {
		t.Fatalf("entity order %v", got)
	}
	if s.EnergyJoules != 500 || strings.Contains(s.EnergyNote, "hosting them") {
		t.Fatalf("energy %v %q", s.EnergyJoules, s.EnergyNote)
	}
}

func TestMigParentsFromRealCapture(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("testdata", "real", "g7e.2xlarge-mig-4x-dcgmi.txt"))
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]string{}
	for _, l := range strings.Split(string(b), "\n") {
		if m := discoveryInstance.FindStringSubmatch(l); m != nil {
			got[m[2]] = m[1]
		}
	}
	if len(got) != 4 || got["0"] != "0" || got["3"] != "0" {
		t.Fatalf("parents %v", got)
	}
}

// TestEnergyWindowMatchesWallTime uses a counter that advances with wall time
// at 250.5 W. The delta must cover the command's run, not the startup probes
// and closing sample around it (#20).
func TestEnergyWindowMatchesWallTime(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_ENERGY_CLOCK=1"}, "--", "sleep", "2").sum
	// The counter brackets the command (2 s), while wall_seconds also covers
	// sampler startup, ~0.5 s on a loaded CI runner. Compare with the command
	// and never more than wall.
	want := 250.5 * 2
	if s.EnergyMethod != "counter" || math.Abs(s.EnergyJoules-want) > 0.15*want || s.EnergyJoules > 250.5*s.WallSeconds*1.05 {
		t.Fatalf("energy %.0f J for a 2 s command (%.2f s wall), want %.0f J ±15%%", s.EnergyJoules, s.WallSeconds, want)
	}
}

// TestSamplerRestartsAfterDmonExit reproduces #72: a streaming dmon exits
// with an error mid-run. tach must record the gap with dmon's error, restart
// it, and keep sampling to the end of the run.
func TestSamplerRestartsAfterDmonExit(t *testing.T) {
	t.Parallel()
	r := runTach(t, []string{"MOCK_STREAM_EXIT_AFTER=2"}, "--", "sleep", "7")
	s := r.sum
	if len(s.SamplingGaps) != 1 || !strings.Contains(s.SamplingGaps[0].Reason, "Host engine connection invalid") || !strings.Contains(s.SamplingGaps[0].Reason, "host engine went away") {
		t.Fatalf("gaps %+v", s.SamplingGaps)
	}
	g := s.SamplingGaps[0]
	if g.StartS < 0.5 || g.EndS <= g.StartS || g.EndS > 5 {
		t.Fatalf("gap %+v", g)
	}
	last, err := strconv.ParseFloat(r.rows[len(r.rows)-1][1], 64)
	if err != nil {
		t.Fatal(err)
	}
	// Sampling resumed and ran to the end of the command.
	if last < s.WallSeconds-1.5 || s.SampleCoverage == nil || *s.SampleCoverage < 0.6 {
		t.Fatalf("last row %.1f s of %.1f s, coverage %v", last, s.WallSeconds, s.SampleCoverage)
	}
	if len(s.Notes) == 0 || !strings.Contains(s.Notes[0], "no samples from") {
		t.Fatalf("notes %q", s.Notes)
	}
}

// TestSamplerRestartsAfterDmonStall: dmon stays alive but prints nothing.
// minStall is shortened, so this test must not run in parallel.
func TestSamplerRestartsAfterDmonStall(t *testing.T) {
	old := minStall
	minStall = time.Second
	defer func() { minStall = old }()
	r := runTach(t, []string{"MOCK_STREAM_STALL_AFTER=3"}, "--interval", "100ms", "--", "sleep", "6")
	s := r.sum
	if len(s.SamplingGaps) != 1 || !strings.Contains(s.SamplingGaps[0].Reason, "no output for") {
		t.Fatalf("gaps %+v", s.SamplingGaps)
	}
	last, _ := strconv.ParseFloat(r.rows[len(r.rows)-1][1], 64)
	if last < s.WallSeconds-1.5 {
		t.Fatalf("sampling did not resume: last row %.1f s of %.1f s", last, s.WallSeconds)
	}
}

// TestPartialSamplingFinding: dmon keeps failing, so most of the run is
// unsampled; the summary must say so instead of presenting it as whole-run.
// minCoverageWall is shortened, so this test must not run in parallel.
func TestPartialSamplingFinding(t *testing.T) {
	old := minCoverageWall
	minCoverageWall = 5
	defer func() { minCoverageWall = old }()
	r := runTach(t, []string{"MOCK_STREAM_DEAD_AFTER=3"}, "--", "sleep", "12")
	s := r.sum
	if s.SamplesExpected < 10 || s.SampleCoverage == nil || *s.SampleCoverage >= 0.5 {
		t.Fatalf("expected %d coverage %v", s.SamplesExpected, s.SampleCoverage)
	}
	if !hasCode(s, "partial_sampling") || !strings.HasPrefix(s.Verdict, "partial sampling") {
		t.Fatalf("findings %+v verdict %q", s.Findings, s.Verdict)
	}
	// One gap, open to the end, with the failed restarts counted in it.
	if len(s.SamplingGaps) != 1 || !strings.Contains(s.SamplingGaps[0].Reason, "still failing after") || s.SamplingGaps[0].EndS < s.WallSeconds-0.5 {
		t.Fatalf("gaps %+v (wall %.1f)", s.SamplingGaps, s.WallSeconds)
	}
}

// TestFullCoverageHasNoGaps: an uneventful run reports full coverage and no gaps.
func TestFullCoverageHasNoGaps(t *testing.T) {
	t.Parallel()
	s := runTach(t, nil, "--", "sleep", "5").sum
	if len(s.SamplingGaps) != 0 || s.SampleCoverage == nil || *s.SampleCoverage < 0.9 || hasCode(s, "partial_sampling") {
		t.Fatalf("gaps %v coverage %v findings %+v", s.SamplingGaps, s.SampleCoverage, s.Findings)
	}
}

// TestRunNoGPUs: the host engine runs but DCGM has no GPUs (#80). tach must
// refuse, and say so instead of blaming nv-hostengine.
func TestRunNoGPUs(t *testing.T) {
	t.Parallel()
	code, _, stderr := execTach(t, "--dcgmi", mockDcgmi(t, "MOCK_NO_GPUS=1"), "--no-imds", "--csv", filepath.Join(t.TempDir(), "x.csv"), "--", "true")
	if code != 1 || !strings.Contains(stderr, "found no GPUs") || strings.Contains(stderr, "Is nv-hostengine running") {
		t.Fatalf("exit %d, stderr %q", code, stderr)
	}
}

// TestRunDCGM48Headers: DCGM 4.8 prints numeric field IDs in dmon headers;
// rows are unchanged, so a run reads the same.
func TestRunDCGM48Headers(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_DCGM48=1"}, "--", "sleep", "1.1").sum
	if !s.DCP || entity(t, s, "GPU", "0").Fields["sm_active"].Mean != 0.85 {
		t.Fatalf("dcp %v fields %v", s.DCP, s.Entities)
	}
}

// TestRunVGPUNoPowerNoEnergy: a g6f vGPU guest (#8) has no profiling, no
// energy counter and power blank in every sample. Energy is unknown, not 0 J.
func TestRunVGPUNoPowerNoEnergy(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_NOPROF=1", "MOCK_NOENERGY=1", "MOCK_NOPOWER=1"}, "--work", "1", "--", "sleep", "2").sum
	if s.DCP || s.EnergyMethod != "none" || s.EnergyJoules != 0 {
		t.Fatalf("dcp %v energy %v %q", s.DCP, s.EnergyJoules, s.EnergyMethod)
	}
	if s.PerUnit == nil || s.PerUnit.Joules != 0 {
		t.Fatalf("per unit %+v", s.PerUnit)
	}
	if !hasCode(s, "no_dcp") || hasCode(s, "starved") || !strings.Contains(s.Findings[0].Text, "vGPU") {
		t.Fatalf("findings %+v", s.Findings)
	}
}

// TestRunRecordsGPUNameAndFP64Scale: the GPU name from `dcgmi discovery -l`
// sets the FP64 scale, and a 1:64 part's fp64_active is judged scaled (#90).
func TestRunRecordsGPUNameAndFP64Scale(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_GPU_NAME=NVIDIA GeForce RTX 5090"}, "--", "sleep", "2").sum
	if s.FP64Scale != 64 || entity(t, s, "GPU", "0").Name != "NVIDIA GeForce RTX 5090" {
		t.Fatalf("scale %v name %q", s.FP64Scale, s.Entities[0].Name)
	}
	if !hasCode(s, "fp64_required") || !strings.Contains(s.Findings[0].Text+findingText(s, "fp64_required"), "1:64") {
		t.Fatalf("findings %+v", s.Findings)
	}
	u := runTach(t, []string{"MOCK_GPU_NAME=NVIDIA Graphics Device"}, "--", "sleep", "2").sum
	if u.FP64Scale != 0 || u.FP64Ratio != 0 || !strings.Contains(strings.Join(u.Notes, " "), "FP64 ratio unknown") {
		t.Fatalf("unknown GPU: scale %v ratio %v notes %q", u.FP64Scale, u.FP64Ratio, u.Notes)
	}
}

// TestRunWithholdsFP64OnUnmeasuredGPU: B300 is in the table (1:64) but how
// DCGM scales its fp64_active is unmeasured, so the mock's fp64_active 0.20
// gets no FP64 verdict either way, and a note says why (#93).
func TestRunWithholdsFP64OnUnmeasuredGPU(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_GPU_NAME=NVIDIA B300 SXM6 AC"}, "--", "sleep", "2").sum
	if s.FP64Ratio != 64 || s.FP64Scale != 0 {
		t.Fatalf("ratio %v scale %v", s.FP64Ratio, s.FP64Scale)
	}
	for _, c := range []string{"fp64_required", "fp64_light", "fp64_unused"} {
		if hasCode(s, c) {
			t.Errorf("%s on an unmeasured GPU: %+v", c, s.Findings)
		}
	}
	if !strings.Contains(strings.Join(s.Notes, " "), "not yet measured for NVIDIA B300 SXM6 AC") {
		t.Fatalf("notes %q", s.Notes)
	}
}

// TestRunNoFP64NoteWithoutProfiling: on a GPU DCGM does not profile there is
// no fp64_active to scale, so no FP64-ratio note (#94, TITAN RTX on janus).
func TestRunNoFP64NoteWithoutProfiling(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_NOPROF=1", "MOCK_GPU_NAME=NVIDIA Graphics Device"}, "--", "sleep", "1.1").sum
	if s.DCP || len(s.Notes) != 0 {
		t.Fatalf("dcp %v notes %q", s.DCP, s.Notes)
	}
}

// TestRunMIGTakesParentFP64Scale: MIG instances of a 1:64 GPU read FP64 on
// the parent's scale, as whole GPUs do (#93; g7e MIG slices read unscaled
// before).
func TestRunMIGTakesParentFP64Scale(t *testing.T) {
	t.Parallel()
	s := runTach(t, []string{"MOCK_MIG=1", "MOCK_GPU_NAME=NVIDIA RTX PRO 6000 Blackwell Server Edition"}, "--entities", "i:0,i:1", "--", "sleep", "2").sum
	if s.FP64Scale != 64 || s.FP64Ratio != 64 {
		t.Fatalf("scale %v ratio %v notes %q", s.FP64Scale, s.FP64Ratio, s.Notes)
	}
}

func findingText(s *Summary, code string) string {
	for _, f := range s.Findings {
		if f.Code == code {
			return f.Text
		}
	}
	return ""
}
