// Copyright 2026 Scott Friedman
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// row is one parsed `dcgmi dmon` data line.
type row struct {
	EntType string // GPU, GPU-I, GPU-CI
	EntID   string
	Vals    []float64 // NaN where dmon printed N/A or a blank
}

// parseDmonLine parses a dmon data line such as
//
//	GPU 0     0.812    0.401    N/A
//	GPU-I 3   0.120    0.050    0.000
//
// Header lines (#Entity, ID) and anything that is not an entity row return
// ok=false. nfields is the number of fields requested; a row with a different
// value count is rejected rather than misaligned.
func parseDmonLine(line string, nfields int) (row, bool) {
	f := strings.Fields(line)
	if len(f) < 2 {
		return row{}, false
	}
	t := f[0]
	if t != "GPU" && !strings.HasPrefix(t, "GPU-") {
		return row{}, false
	}
	if len(f)-2 != nfields {
		return row{}, false
	}
	r := row{EntType: t, EntID: f[1], Vals: make([]float64, nfields)}
	for i, s := range f[2:] {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			v = math.NaN()
		}
		r.Vals[i] = v
	}
	return r, true
}

func dmonArgs(fields []field, intervalMs, count int, entities string) []string {
	args := []string{"dmon", "-e", fieldIDs(fields), "-d", strconv.Itoa(intervalMs)}
	if count > 0 {
		args = append(args, "-c", strconv.Itoa(count))
	}
	if entities != "" {
		args = append(args, "-i", entities)
	}
	return args
}

// dmonOnce runs a short dmon and returns the parsed rows.
func dmonOnce(bin string, fields []field, entities string, count int) ([]row, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, dmonArgs(fields, 100, count, entities)...).CombinedOutput()
	var rows []row
	for _, line := range strings.Split(string(out), "\n") {
		if r, ok := parseDmonLine(line, len(fields)); ok {
			rows = append(rows, r)
		}
	}
	if len(rows) == 0 {
		msg := strings.TrimSpace(string(out))
		if err != nil {
			return nil, fmt.Errorf("dcgmi dmon: %v: %s", err, msg)
		}
		return nil, fmt.Errorf("dcgmi dmon returned no entity rows: %s", msg)
	}
	return rows, nil
}

// probeDCGM reports whether DCP fields return numbers here. It takes a few
// samples because the first one after group creation can be blank.
//
// A failed profiling probe alone does not mean "no DCP": when dcgmi cannot
// reach nv-hostengine every query fails. So it then probes one device field,
// and if that fails too it returns the error, so the caller can say dcgmi is
// unusable instead of recording an empty run as a device-only one.
func probeDCGM(bin, entities string) (dcp bool, err error) {
	rows, perr := dmonOnce(bin, []field{fSMActive}, entities, 3)
	for _, r := range rows {
		if !math.IsNaN(r.Vals[0]) {
			return true, nil
		}
	}
	if perr == nil {
		return false, nil
	}
	if _, err := dmonOnce(bin, deviceFields[:1], entities, 1); err != nil {
		return false, err
	}
	return false, nil
}

// supportedFields returns the fields dmon accepts as a set here, and the
// names of those it does not. DCGM rejects a whole watch set when one field
// is unsupported ("Error setting watches. Result: -6: Feature not supported";
// fp64_active on an L40S), so when the set fails each field is tried alone.
// The error is non-nil only when the set still fails without them.
func supportedFields(bin string, fields []field, entities string) (ok []field, unsupported []string, err error) {
	if _, err := dmonOnce(bin, fields, entities, 1); err == nil {
		return fields, nil, nil
	}
	for _, f := range fields {
		if _, err := dmonOnce(bin, []field{f}, entities, 1); err != nil {
			unsupported = append(unsupported, f.Name)
			continue
		}
		ok = append(ok, f)
	}
	if len(ok) == 0 {
		return nil, unsupported, fmt.Errorf("dcgmi dmon accepts none of the requested fields")
	}
	if _, err := dmonOnce(bin, ok, entities, 1); err != nil {
		return nil, unsupported, fmt.Errorf("dcgmi dmon rejects the requested fields together, though each works alone: %v", err)
	}
	return ok, unsupported, nil
}

// readEnergy returns the energy counter (mJ) per whole GPU.
//
// DCGM has no per-instance energy counter: GPU-I rows repeat the whole GPU's
// value on every instance, so they are never summed. When only MIG instances
// were requested, the counter is read from their parent GPUs instead, once
// per GPU (viaParents reports this).
func readEnergy(bin, entities string) (mj map[string]float64, viaParents bool, err error) {
	rows, err := dmonOnce(bin, []field{{ID: energyFieldID, Name: "energy_mj"}}, entities, 1)
	if err != nil {
		return nil, false, err
	}
	out := map[string]float64{}
	var instances []string
	for _, r := range rows {
		switch {
		case r.EntType == "GPU" && !math.IsNaN(r.Vals[0]):
			out[r.EntID] = r.Vals[0]
		case r.EntType == "GPU-I":
			instances = append(instances, r.EntID)
		}
	}
	if len(out) > 0 {
		return out, false, nil
	}
	if len(instances) == 0 {
		return nil, false, fmt.Errorf("no whole-GPU energy readings")
	}
	parents, err := migParents(bin)
	if err != nil {
		return nil, false, fmt.Errorf("MIG instances only, and their parent GPUs are unknown: %w", err)
	}
	seen := map[string]bool{}
	var gpus []string
	for _, id := range instances {
		if g, ok := parents[id]; ok && !seen[g] {
			seen[g] = true
			gpus = append(gpus, g)
		}
	}
	if len(gpus) == 0 {
		return nil, false, fmt.Errorf("no parent GPU found for MIG instances %s", strings.Join(instances, ","))
	}
	out, _, err = readEnergy(bin, strings.Join(gpus, ","))
	return out, true, err
}

// pcieLink is a negotiated PCIe link: generation and lane count.
type pcieLink struct{ Gen, Width int }

func (l pcieLink) String() string { return fmt.Sprintf("gen%d x%d", l.Gen, l.Width) }

// pcieLaneGBs is the per-lane, per-direction rate after encoding, in GB/s:
// the usual x16 figures (4, 8, 15.75, 31.5, 63, 121) over 16, so Gen5 x16 is
// 63 and Gen4 x8 is 15.75 exactly.
var pcieLaneGBs = map[int]float64{1: 0.25, 2: 0.5, 3: 0.984375, 4: 1.96875, 5: 3.9375, 6: 7.5625}

// GBs is the link's line rate per direction, or 0 for an unknown generation.
func (l pcieLink) GBs() float64 { return pcieLaneGBs[l.Gen] * float64(l.Width) }

// readPCIeLink returns the slowest negotiated link among the whole GPUs
// measured, from DCGM's max link gen (235) and current width (238). Like the
// energy counter, the link is a whole-GPU property: with MIG instances only,
// it is read from their parent GPUs.
func readPCIeLink(bin, entities string) (pcieLink, error) {
	rows, err := dmonOnce(bin, []field{fPCIeMaxGen, fPCIeWidth}, entities, 1)
	if err != nil {
		return pcieLink{}, err
	}
	var instances []string
	for _, r := range rows {
		if r.EntType == "GPU-I" {
			instances = append(instances, r.EntID)
		}
	}
	if l, sawGPU := slowestLink(rows); sawGPU || len(instances) == 0 {
		return l, linkErr(l)
	}
	parents, err := migParents(bin)
	if err != nil {
		return pcieLink{}, fmt.Errorf("MIG instances only, and their parent GPUs are unknown: %w", err)
	}
	seen := map[string]bool{}
	var gpus []string
	for _, id := range instances {
		if g, ok := parents[id]; ok && !seen[g] {
			seen[g] = true
			gpus = append(gpus, g)
		}
	}
	if len(gpus) == 0 {
		return pcieLink{}, fmt.Errorf("no parent GPU found for MIG instances %s", strings.Join(instances, ","))
	}
	if rows, err = dmonOnce(bin, []field{fPCIeMaxGen, fPCIeWidth}, strings.Join(gpus, ","), 1); err != nil {
		return pcieLink{}, err
	}
	l, _ := slowestLink(rows)
	return l, linkErr(l)
}

// slowestLink returns the slowest valid link among the whole-GPU rows, and
// whether there were any whole-GPU rows. N/A (NaN) and out-of-range values
// are skipped.
func slowestLink(rows []row) (best pcieLink, sawGPU bool) {
	for _, r := range rows {
		if r.EntType != "GPU" {
			continue
		}
		sawGPU = true
		gen, width := r.Vals[0], r.Vals[1]
		if !(gen == math.Trunc(gen) && width == math.Trunc(width) && width >= 1 && width <= 32) {
			continue
		}
		l := pcieLink{int(gen), int(width)}
		if l.GBs() > 0 && (best.Gen == 0 || l.GBs() < best.GBs()) {
			best = l
		}
	}
	return best, sawGPU
}

func linkErr(l pcieLink) error {
	if l.Gen == 0 {
		return fmt.Errorf("DCGM reports no usable PCIe link generation and width")
	}
	return nil
}

// discoveryName matches a GPU line of `dcgmi discovery -l`:
//
//	| 0      | Name: NVIDIA GeForce RTX 5090                 |
var discoveryName = regexp.MustCompile(`^\|\s*(\d+)\s*\|\s*Name:\s*(.*?)\s*\|\s*$`)

// gpuNames maps GPU index to the name DCGM reports, or nil if unavailable.
func gpuNames(bin string) map[string]string {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "discovery", "-l").CombinedOutput()
	if err != nil {
		return nil
	}
	m := map[string]string{}
	for _, l := range strings.Split(string(out), "\n") {
		if g := discoveryName.FindStringSubmatch(strings.TrimSpace(l)); g != nil {
			m[g[1]] = g[2]
		}
	}
	return m
}

// discoveryInstance matches a GPU instance line of `dcgmi discovery -c`:
//
//	| -> I 0/3          | GPU Instance (EntityID: 0)          |
var discoveryInstance = regexp.MustCompile(`->\s*I\s+(\d+)/\d+\s*\|\s*GPU Instance \(EntityID:\s*(\d+)\)`)

// migParents maps each MIG GPU instance entity ID to its parent GPU index.
func migParents(bin string) (map[string]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "discovery", "-c").CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("dcgmi discovery -c: %v: %s", err, strings.TrimSpace(string(out)))
	}
	m := map[string]string{}
	for _, l := range strings.Split(string(out), "\n") {
		if g := discoveryInstance.FindStringSubmatch(l); g != nil {
			m[g[2]] = g[1]
		}
	}
	if len(m) == 0 {
		return nil, fmt.Errorf("dcgmi discovery -c listed no GPU instances")
	}
	return m, nil
}

// sampler runs a streaming `dcgmi dmon` for the whole run and delivers
// timestamped rows. dmon can exit or go silent mid-run (#72: 9-75% of some
// runs sampled, with no warning), so the sampler supervises it: when dmon
// exits, or prints nothing for stallAfter while the command still runs, the
// gap is recorded with dmon's own error and dmon is started again.
type sampler struct {
	bin      string
	args     []string
	nfields  int
	stall    time.Duration
	onRow    func(time.Time, row)
	stopCh   chan struct{}
	done     chan struct{}
	stopOnce sync.Once

	mu      sync.Mutex
	cmd     *exec.Cmd
	stderr  *tailBuffer
	lastRow time.Time
	gaps    []sampleGap
	open    int // index of the gap waiting for its first row, or -1
}

// sampleGap is a stretch of the run with no samples. End is zero if sampling
// never resumed.
type sampleGap struct {
	Start, End time.Time
	Reason     string
}

// minStall is the shortest silence treated as a hung dmon; the threshold is
// the larger of this and ten sample intervals. A var so tests can shorten it.
var minStall = 15 * time.Second

// tailBuffer keeps the last few KiB written to it: enough of dmon's stderr to
// explain a failure, bounded however long the run.
type tailBuffer struct {
	mu sync.Mutex
	b  []byte
}

const tailMax = 4096

func (t *tailBuffer) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.b = append(t.b, p...)
	if len(t.b) > tailMax {
		t.b = append([]byte(nil), t.b[len(t.b)-tailMax:]...)
	}
	return len(p), nil
}

func (t *tailBuffer) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return string(t.b)
}

func startSampler(bin string, fields []field, interval time.Duration, entities string, onRow func(time.Time, row)) (*sampler, error) {
	s := &sampler{
		bin:     bin,
		args:    dmonArgs(fields, int(interval/time.Millisecond), 0, entities),
		nfields: len(fields),
		stall:   max(minStall, 10*interval),
		onRow:   onRow,
		stopCh:  make(chan struct{}),
		done:    make(chan struct{}),
		open:    -1,
	}
	cmd, rd, err := s.launch()
	if err != nil {
		return nil, err
	}
	go s.supervise(cmd, rd)
	return s, nil
}

// launch starts one dmon and a reader for its rows; rd closes at end of output.
func (s *sampler) launch() (*exec.Cmd, chan struct{}, error) {
	cmd := exec.Command(s.bin, s.args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, err
	}
	tb := &tailBuffer{}
	cmd.Stderr = tb
	// Its own process group, so a Ctrl-C meant for the wrapped command does
	// not stop sampling while that command shuts down. tach stops it in
	// stop(); if tach dies first, dmon exits on its next write to the pipe.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		return nil, nil, fmt.Errorf("start dcgmi dmon: %w", err)
	}
	s.mu.Lock()
	s.cmd, s.stderr, s.lastRow = cmd, tb, time.Now()
	s.mu.Unlock()
	rd := make(chan struct{})
	go func() {
		defer close(rd)
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			if r, ok := parseDmonLine(sc.Text(), s.nfields); ok {
				s.row(time.Now(), r)
			}
		}
	}()
	return cmd, rd, nil
}

func (s *sampler) row(ts time.Time, r row) {
	s.mu.Lock()
	s.lastRow = ts
	if s.open >= 0 {
		s.gaps[s.open].End = ts
		s.open = -1
	}
	s.mu.Unlock()
	s.onRow(ts, r)
}

// supervise waits on the running dmon and restarts it when it exits or
// stalls, until stop.
func (s *sampler) supervise(cmd *exec.Cmd, rd chan struct{}) {
	defer close(s.done)
	failures := 0
	for {
		reason, stopped := s.wait(cmd, rd)
		if stopped {
			return
		}
		// A restart that dies before its first row extends the open gap
		// rather than starting an overlapping one.
		s.mu.Lock()
		hadRows := s.open < 0
		if hadRows {
			failures = 0
			s.gaps = append(s.gaps, sampleGap{Start: s.lastRow, Reason: reason})
			s.open = len(s.gaps) - 1
		} else {
			failures++
			s.gaps[s.open].Reason = fmt.Sprintf("%s (still failing after %d restart(s))", reason, failures)
		}
		s.mu.Unlock()
		warnf("dcgmi dmon stopped mid-run (%s); restarting it.", reason)
		backoff := min(time.Second<<min(failures, 5), 30*time.Second)
		for {
			select {
			case <-s.stopCh:
				return
			case <-time.After(backoff):
			}
			var err error
			if cmd, rd, err = s.launch(); err == nil {
				break
			}
			s.mu.Lock()
			s.gaps[s.open].Reason += "; restart failed: " + err.Error()
			s.mu.Unlock()
			backoff = min(2*backoff, 30*time.Second)
		}
	}
}

// wait blocks until dmon ends, stalls, or stop is called. It returns why dmon
// ended, or stopped=true when tach is stopping it.
func (s *sampler) wait(cmd *exec.Cmd, rd chan struct{}) (reason string, stopped bool) {
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case <-rd:
			err := cmd.Wait()
			return exitReason(err, s.lastStderr()), false
		case <-s.stopCh:
			signalGroup(cmd, interruptSignal)
			select {
			case <-rd:
			case <-time.After(3 * time.Second):
				signalGroup(cmd, syscall.SIGKILL)
				<-rd
			}
			_ = cmd.Wait()
			return "", true
		case <-tick.C:
			s.mu.Lock()
			quiet := time.Since(s.lastRow)
			s.mu.Unlock()
			if quiet >= s.stall {
				// Read where dmon is stuck before killing it. dmon's own
				// DCGM requests time out after 60 s, so a long silence with
				// wchan pipe_write means tach stopped reading, not DCGM.
				where := procState(cmd)
				signalGroup(cmd, syscall.SIGKILL)
				<-rd
				_ = cmd.Wait()
				return fmt.Sprintf("no output for %s with dmon still running%s", quiet.Round(time.Second), where), false
			}
		}
	}
}

// procState describes a running process from /proc on Linux (state and the
// kernel function it waits in), or "" where /proc is unavailable.
func procState(cmd *exec.Cmd) string {
	if cmd.Process == nil {
		return ""
	}
	dir := fmt.Sprintf("/proc/%d/", cmd.Process.Pid)
	stat, err := os.ReadFile(dir + "stat")
	if err != nil {
		return ""
	}
	// Field 3, after the parenthesised command name (which may hold spaces).
	state := ""
	if i := strings.LastIndexByte(string(stat), ')'); i >= 0 {
		if f := strings.Fields(string(stat)[i+1:]); len(f) > 0 {
			state = f[0]
		}
	}
	wchan, _ := os.ReadFile(dir + "wchan")
	return fmt.Sprintf(" (state %s, wchan %s)", state, strings.TrimSpace(string(wchan)))
}

// dmonExitHints names the likely cause for dmon's known exit statuses (its
// DCGM return code, as 8 bits). 235 was measured on a g7e.2xlarge: needrestart,
// run by unattended-upgrade after library upgrades on a fresh instance,
// restarted nvidia-dcgm.service and every dmon lost its host engine (#72).
var dmonExitHints = map[int]string{
	235: "the DCGM host engine went away (nvidia-dcgm restarted or crashed; on a fresh instance often unattended-upgrade/needrestart)",
	245: "a DCGM request timed out after 60 s (host engine busy or wedged)",
	242: "DCGM returned no data",
}

// exitReason describes how dmon ended, with the last line of its stderr and,
// for a known exit status, the likely cause.
func exitReason(err error, stderr string) string {
	why := "exited"
	if err != nil {
		why = "exited: " + err.Error()
	}
	lines := strings.Split(strings.TrimSpace(stderr), "\n")
	if last := strings.TrimSpace(lines[len(lines)-1]); last != "" {
		why += ": " + last
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		if hint, ok := dmonExitHints[ee.ExitCode()]; ok {
			why += " [" + hint + "]"
		}
	}
	return why
}

// signalGroup signals dmon's process group, so a dcgmi wrapper script (or
// anything dmon spawns) gets the signal too.
func signalGroup(cmd *exec.Cmd, sig os.Signal) {
	if cmd.Process == nil {
		return
	}
	if ss, ok := sig.(syscall.Signal); ok {
		_ = syscall.Kill(-cmd.Process.Pid, ss)
		return
	}
	_ = cmd.Process.Signal(sig)
}

// stop ends sampling and waits for the last rows to drain.
func (s *sampler) stop() {
	s.stopOnce.Do(func() { close(s.stopCh) })
	<-s.done
}

// lastStderr is the stderr tail of the most recent dmon.
func (s *sampler) lastStderr() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stderr == nil {
		return ""
	}
	return s.stderr.String()
}

// sampleGaps returns the recorded gaps.
func (s *sampler) sampleGaps() []sampleGap {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]sampleGap(nil), s.gaps...)
}
