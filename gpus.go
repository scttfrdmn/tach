// Copyright 2026 Scott Friedman
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"io"
	"strings"
)

// gpuSpec is one row of the GPU arithmetic reference (#93): NVIDIA's dense
// peak rates, the FP64:FP32 ratio, and how DCGM's fp64_active reads on that
// architecture. The sources and the measurements behind each row are on #93;
// src names the datasheet.
type gpuSpec struct {
	name string   // display name
	aws  string   // EC2 families with this GPU, "" if none
	keys []string // name tokens to match; see lookupGPU
	cc   string   // CUDA compute capability
	// Dense peak at boost clock, TFLOP/s (INT8: TOP/s). 0: none, or not
	// published. NVIDIA prints many tensor rates with 2:4 sparsity only;
	// these are dense.
	fp64, fp64T, fp32, tf32, bf16, fp8, fp4, int8 float64
	memGB, memTBs                                 float64
	ratio                                         float64 // FP32:FP64 throughput
	// scale turns fp64_active into the share of this GPU's own FP64 units
	// busy. On reduced-FP64 GPUs DCGM reports a share of a full-rate pipe:
	// an RTX 5090 with its FP64 units saturated (2.01 TFLOP/s, 100% of
	// 170 SMs x 2 units x 2 FLOP x clock) reads 0.0156 = 1/64 (#90, #93).
	// 0: not established for this architecture, so FP64 verdicts are
	// withheld rather than guessed.
	scale float64
	basis string // how scale is known
	src   string
}

const (
	basisMeasured = "measured"         // calibrated with scripts/hw/fma.cu on this chip
	basisSameChip = "same chip"        // a measured chip in another product
	basisArch     = "by architecture"  // same FP64 design as a measured chip
	basisOwnPipe  = "own pipe"         // FP64-class: fp64_active is its own FP64 pipe (#86, #89)
	basisNone     = "not measured yet" // scale 0
)

// Sources (full list with links on #93).
const (
	srcVolta        = "V100 datasheet r5; Volta whitepaper"
	srcA100         = "A100 datasheet r4"
	srcA30          = "A30 datasheet"
	srcH100         = "H100 product page; H100 datasheet 2430615"
	srcH200         = "H200 product page"
	srcGH200        = "GH200 datasheet"
	srcBlackwell    = "Blackwell datasheet 4204213 (Oct 2025)"
	srcUltra        = "Blackwell Ultra datasheet 4169750 (Oct 2025)"
	srcRubin        = "HGX and Vera Rubin NVL72 pages; Inside the Vera Rubin platform (Mar 2026)"
	srcTuring       = "Turing whitepaper"
	srcGA102        = "GA102 whitepaper v2"
	srcAda          = "Ada whitepaper"
	srcRTXPro       = "RTX PRO Blackwell whitepaper v1.1"
	srcRTXBlackwell = "RTX Blackwell whitepaper v1.1"
)

// gpuTable is matched in order, so a specific entry precedes the general one
// for the same chip. Rows without rates (fp32 0) only classify a family.
var gpuTable = []gpuSpec{
	// FP64-class data-centre GPUs.
	{name: "V100 SXM2", aws: "p3dn", keys: []string{"V100 SXM2", "V100 SXM3"}, cc: "7.0", fp64: 7.8, fp32: 15.7, bf16: 125, memGB: 32, memTBs: 0.9, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcVolta},
	{name: "V100 PCIe", keys: []string{"V100 PCIE"}, cc: "7.0", fp64: 7, fp32: 14, bf16: 112, memGB: 32, memTBs: 0.9, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcVolta},
	{name: "V100S PCIe", keys: []string{"V100S"}, cc: "7.0", fp64: 8.2, fp32: 16.4, bf16: 130, memGB: 32, memTBs: 1.134, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcVolta},
	{name: "V100", keys: []string{"V100", "TITAN V"}, cc: "7.0", ratio: 2, scale: 1, basis: basisOwnPipe},
	{name: "A100 80GB", aws: "p4de", keys: []string{"A100 SXM4 80GB", "A100 80GB"}, cc: "8.0", fp64: 9.7, fp64T: 19.5, fp32: 19.5, tf32: 156, bf16: 312, int8: 624, memGB: 80, memTBs: 2.039, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcA100},
	{name: "A100 40GB", aws: "p4d", keys: []string{"A100"}, cc: "8.0", fp64: 9.7, fp64T: 19.5, fp32: 19.5, tf32: 156, bf16: 312, int8: 624, memGB: 40, memTBs: 1.555, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcA100},
	{name: "A800", keys: []string{"A800"}, cc: "8.0", ratio: 2, scale: 1, basis: basisOwnPipe},
	{name: "A30", keys: []string{"A30"}, cc: "8.0", fp64: 5.2, fp64T: 10.3, fp32: 10.3, tf32: 82, bf16: 165, int8: 330, memGB: 24, memTBs: 0.933, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcA30},
	{name: "H100 PCIe", keys: []string{"H100 PCIE"}, cc: "9.0", fp64: 26, fp64T: 51, fp32: 51, tf32: 378, bf16: 756, fp8: 1513, int8: 1513, memGB: 80, memTBs: 2.0, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcH100},
	{name: "H100 NVL", keys: []string{"H100 NVL"}, cc: "9.0", fp64: 30, fp64T: 60, fp32: 60, tf32: 417, bf16: 835, fp8: 1670, int8: 1670, memGB: 94, memTBs: 3.9, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcH100},
	{name: "H100 SXM", aws: "p5", keys: []string{"H100"}, cc: "9.0", fp64: 34, fp64T: 67, fp32: 67, tf32: 494, bf16: 990, fp8: 1979, int8: 1979, memGB: 80, memTBs: 3.35, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcH100},
	{name: "H200 NVL", keys: []string{"H200 NVL"}, cc: "9.0", fp64: 30, fp64T: 60, fp32: 60, tf32: 417, bf16: 835, fp8: 1670, int8: 1670, memGB: 141, memTBs: 4.8, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcH200},
	{name: "H200 SXM", aws: "p5e, p5en", keys: []string{"H200"}, cc: "9.0", fp64: 34, fp64T: 67, fp32: 67, tf32: 494, bf16: 990, fp8: 1979, int8: 1979, memGB: 141, memTBs: 4.8, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcH200},
	{name: "GH200", keys: []string{"GH200"}, cc: "9.0", fp64: 34, fp64T: 67, fp32: 67, tf32: 494, bf16: 990, fp8: 1979, int8: 1979, memGB: 96, memTBs: 4.0, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcGH200},
	{name: "B200", aws: "p6-b200", keys: []string{"B200"}, cc: "10.0", fp64: 37, fp64T: 37, fp32: 75, tf32: 1100, bf16: 2250, fp8: 4500, fp4: 9000, int8: 4500, memGB: 180, memTBs: 7.7, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcBlackwell},
	{name: "GB200", aws: "p6e-gb200", keys: []string{"GB200"}, cc: "10.0", fp64: 40, fp64T: 40, fp32: 80, tf32: 1250, bf16: 2500, fp8: 5000, fp4: 10000, int8: 5000, memGB: 186, memTBs: 8.0, ratio: 2, scale: 1, basis: basisOwnPipe, src: srcBlackwell},
	// Rubin: 33 TF FP64 at about 1:4; FP64 matrix work only by emulation on
	// the tensor cores. How DCGM normalises its fp64_active is unmeasured.
	{name: "Rubin", aws: "p7-rubin, p7-verarubin", keys: []string{"VR NVL72", "RUBIN"}, cc: "10.7", fp64: 33, fp32: 130, tf32: 2000, bf16: 4000, fp8: 17500, fp4: 35000, int8: 250, memGB: 288, memTBs: 22, ratio: 4, basis: basisNone, src: srcRubin},

	// Reduced-FP64 data-centre GPUs. Blackwell Ultra keeps 2 FP64 units per
	// SM (1.2 TF); whether DCGM reads them against B200's 64 or FP32's 128
	// lanes is unmeasured, so no scale yet (#93).
	{name: "B300", aws: "p6-b300", keys: []string{"B300"}, cc: "10.3", fp64: 1.2, fp64T: 1.2, fp32: 75, tf32: 1100, bf16: 2250, fp8: 4500, fp4: 14000, int8: 153.5, memGB: 270, memTBs: 7.7, ratio: 64, basis: basisNone, src: srcUltra},
	{name: "GB300", aws: "p6e-gb300", keys: []string{"GB300"}, cc: "10.3", fp64: 1.3, fp64T: 1.3, fp32: 80, tf32: 1250, bf16: 2500, fp8: 5000, fp4: 15000, int8: 165, memGB: 279, memTBs: 8.0, ratio: 64, basis: basisNone, src: srcUltra},
	// H800: export Hopper with FP64 cut to about 1 TF (secondary sources).
	{name: "H800", keys: []string{"H800"}, cc: "9.0", ratio: 64, basis: basisNone},

	// Turing, 1:32: 2 FP64 units per SM against 64 FP32 lanes. The scale
	// follows the 1:64 parts' full-rate normalisation; not calibrated:
	// DCGM does not profile TITAN RTX (janus, #93), and no T4 run exists.
	// FP64 is derived as FP32/ratio; NVIDIA publishes none for these parts.
	// For T4 and Turing pro parts "BF16/FP16" is FP16 (no BF16), at full
	// rate with FP32 accumulate.
	{name: "T4", aws: "g4dn", keys: []string{"T4"}, cc: "7.5", fp64: 0.254, fp32: 8.1, bf16: 65, int8: 130, memGB: 16, memTBs: 0.32, ratio: 32, scale: 32, basis: basisArch, src: srcTuring},
	// T4G: NVIDIA's AWS datasheet gives a quarter of T4's tensor rates.
	{name: "T4G", aws: "g5g", keys: []string{"T4G"}, cc: "7.5", fp64: 0.254, fp32: 8.1, bf16: 16.3, int8: 32.5, memGB: 16, memTBs: 0.32, ratio: 32, scale: 32, basis: basisArch, src: "AWS/NVIDIA T4G datasheet (Feb 2022)"},
	{name: "TITAN RTX", keys: []string{"TITAN RTX"}, cc: "7.5", fp64: 0.51, fp32: 16.3, bf16: 130.5, int8: 261, memGB: 24, memTBs: 0.672, ratio: 32, scale: 32, basis: basisArch, src: srcGA102 + " (Table 9)"},
	{name: "Quadro RTX 8000", keys: []string{"QUADRO RTX 8000"}, cc: "7.5", fp64: 0.51, fp32: 16.3, bf16: 130.5, int8: 261, memGB: 48, memTBs: 0.672, ratio: 32, scale: 32, basis: basisArch, src: srcTuring},
	{name: "Quadro RTX 6000", keys: []string{"QUADRO RTX 6000"}, cc: "7.5", fp64: 0.51, fp32: 16.3, bf16: 130.5, int8: 261, memGB: 24, memTBs: 0.672, ratio: 32, scale: 32, basis: basisArch, src: srcTuring},
	{name: "Quadro RTX (Turing)", keys: []string{"QUADRO RTX*"}, cc: "7.5", ratio: 32, scale: 32, basis: basisArch},
	{name: "GeForce RTX 20 (Turing)", keys: []string{"GEFORCE RTX 20*", "GEFORCE GTX 16*"}, cc: "7.5", ratio: 32, scale: 32, basis: basisArch},

	// Ampere GA10x, Ada and Blackwell GB20x professional and client parts,
	// 1:64: 2 FP64 units per SM against 128 FP32 lanes. FP64 derived as
	// FP32/64. A10G, L4 and L40S have no fp64_active in DCGM (#11, #93); the
	// scale applies where the field exists.
	{name: "A10G", aws: "g5", keys: []string{"A10G"}, cc: "8.6", fp64: 0.547, fp32: 35, tf32: 35, bf16: 70, int8: 140, memGB: 24, memTBs: 0.6, ratio: 64, scale: 64, basis: basisArch, src: "AWS/NVIDIA A10G datasheet (Feb 2022)"},
	{name: "A10", keys: []string{"A10"}, cc: "8.6", fp64: 0.488, fp32: 31.2, tf32: 62.5, bf16: 125, int8: 250, memGB: 24, memTBs: 0.6, ratio: 64, scale: 64, basis: basisArch, src: "A10 datasheet"},
	{name: "A40", keys: []string{"A40"}, cc: "8.6", fp64: 0.584, fp32: 37.4, tf32: 74.8, bf16: 149.7, int8: 299.3, memGB: 48, memTBs: 0.696, ratio: 64, scale: 64, basis: basisArch, src: "A40 datasheet; " + srcGA102},
	{name: "A16 (per GPU)", keys: []string{"A16"}, cc: "8.6", fp64: 0.07, fp32: 4.5, tf32: 9, bf16: 17.9, int8: 35.9, memGB: 16, memTBs: 0.2, ratio: 64, scale: 64, basis: basisArch, src: "A16 datasheet"},
	{name: "A2", keys: []string{"A2"}, cc: "8.6", ratio: 64, scale: 64, basis: basisArch},
	{name: "RTX A6000", keys: []string{"RTX A6000"}, cc: "8.6", fp64: 0.605, fp32: 38.7, tf32: 77.4, bf16: 154.8, int8: 309.7, memGB: 48, memTBs: 0.768, ratio: 64, scale: 64, basis: basisArch, src: srcGA102 + "; " + srcRTXPro},
	{name: "RTX A (Ampere)", keys: []string{"RTX A*"}, cc: "8.6", ratio: 64, scale: 64, basis: basisArch},
	{name: "L4", aws: "g6, gr6, g6f, gr6f", keys: []string{"L4"}, cc: "8.9", fp64: 0.473, fp32: 30.3, tf32: 60, bf16: 121, fp8: 242, int8: 242, memGB: 24, memTBs: 0.3, ratio: 64, scale: 64, basis: basisArch, src: "L4 product page; " + srcAda},
	{name: "L40S", aws: "g6e", keys: []string{"L40S"}, cc: "8.9", fp64: 1.43, fp32: 91.6, tf32: 183, bf16: 362, fp8: 733, int8: 733, memGB: 48, memTBs: 0.864, ratio: 64, scale: 64, basis: basisArch, src: "L40S product page"},
	{name: "L40", keys: []string{"L40"}, cc: "8.9", fp64: 1.414, fp32: 90.5, tf32: 90.5, bf16: 181, fp8: 362, int8: 362, memGB: 48, memTBs: 0.864, ratio: 64, scale: 64, basis: basisArch, src: "L40 datasheet; " + srcAda},
	{name: "RTX 6000 Ada", keys: []string{"RTX 6000 ADA*"}, cc: "8.9", fp64: 1.42, fp32: 91.1, tf32: 182.1, bf16: 364, fp8: 728.5, int8: 728.5, memGB: 48, memTBs: 0.96, ratio: 64, scale: 64, basis: basisArch, src: srcRTXPro},
	{name: "RTX Ada", keys: []string{"ADA GENERATION"}, cc: "8.9", ratio: 64, scale: 64, basis: basisArch},
	// RTX PRO 6000 Server: NVIDIA prints FP16 1 PF, FP8 2 PF, FP4 4 PF with no
	// sparsity note; they fit 2:4-sparse rates, so dense is half. TF32 234 as
	// printed (dense at ~2.43 GHz). Measured BF16 GEMM: 399 TF at 2160 MHz
	// (g7e, #11), i.e. full-rate FP32 accumulate.
	{name: "RTX PRO 6000 Blackwell Server", aws: "g7e", keys: []string{"RTX PRO 6000 BLACKWELL SERVER*"}, cc: "12.0", fp64: 1.875, fp32: 120, tf32: 234, bf16: 500, fp8: 1000, fp4: 2000, memGB: 96, memTBs: 1.597, ratio: 64, scale: 64, basis: basisSameChip, src: "RTX PRO 6000 Server Edition product page"},
	{name: "RTX PRO 6000 Blackwell Max-Q", keys: []string{"RTX PRO 6000 BLACKWELL MAX Q*"}, cc: "12.0", fp64: 1.71, fp32: 109.7, tf32: 219.5, bf16: 438.9, fp8: 877.9, fp4: 1755.7, int8: 877.9, memGB: 96, memTBs: 1.792, ratio: 64, scale: 64, basis: basisSameChip, src: srcRTXPro},
	{name: "RTX PRO 6000 Blackwell Workstation", keys: []string{"RTX PRO 6000*"}, cc: "12.0", fp64: 1.97, fp32: 126, tf32: 251.9, bf16: 503.8, fp8: 1007.6, fp4: 2015.2, int8: 1007.6, memGB: 96, memTBs: 1.792, ratio: 64, scale: 64, basis: basisSameChip, src: srcRTXPro},
	// RTX PRO 4500 Server: TF32 printed as 203 = 4x FP32 can only be sparse, so
	// every printed tensor rate is halved here.
	{name: "RTX PRO 4500 Blackwell Server", aws: "g7", keys: []string{"RTX PRO 4500 BLACKWELL SERVER*"}, cc: "12.0", fp64: 0.8, fp32: 51, tf32: 101.5, bf16: 203, fp8: 405.5, fp4: 800, memGB: 32, memTBs: 0.8, ratio: 64, scale: 64, basis: basisArch, src: "RTX PRO 4500 Server Edition product page"},
	// Workstation PRO 5000/4500/4000: NVIDIA publishes FP32 and FP4 only.
	{name: "RTX PRO 5000 Blackwell", keys: []string{"RTX PRO 5000*"}, cc: "12.0", fp64: 1.02, fp32: 65, fp4: 1032, memGB: 48, memTBs: 1.344, ratio: 64, scale: 64, basis: basisArch, src: "RTX PRO 5000 datasheet"},
	{name: "RTX PRO 4500 Blackwell", keys: []string{"RTX PRO 4500*"}, cc: "12.0", fp64: 0.79, fp32: 51, fp4: 808.5, memGB: 32, memTBs: 0.896, ratio: 64, scale: 64, basis: basisArch, src: "RTX PRO 4500 datasheet"},
	{name: "RTX PRO 4000 Blackwell", keys: []string{"RTX PRO 4000*"}, cc: "12.0", fp64: 0.58, fp32: 37, fp4: 589, memGB: 24, memTBs: 0.672, ratio: 64, scale: 64, basis: basisArch, src: "RTX PRO 4000 datasheet (Jun 2026)"},
	{name: "RTX PRO Blackwell", keys: []string{"RTX PRO*"}, cc: "12.0", ratio: 64, scale: 64, basis: basisArch},
	// GeForce: TF32, and FP16/BF16/FP8 with FP32 accumulate, run at half the
	// FP16-accumulate rate; those half rates are listed (#93). FP4 and INT8
	// are full rate.
	{name: "GeForce RTX 5090", keys: []string{"GEFORCE RTX 5090"}, cc: "12.0", fp64: 1.64, fp32: 104.8, tf32: 104.8, bf16: 209.5, fp8: 419, fp4: 1676, int8: 838, memGB: 32, memTBs: 1.792, ratio: 64, scale: 64, basis: basisMeasured, src: srcRTXBlackwell},
	{name: "GeForce RTX 50 (Blackwell)", keys: []string{"GEFORCE RTX 50*"}, cc: "12.0", ratio: 64, scale: 64, basis: basisArch},
	{name: "GeForce RTX 4090", keys: []string{"GEFORCE RTX 4090"}, cc: "8.9", fp64: 1.29, fp32: 82.6, tf32: 82.6, bf16: 165.2, fp8: 330.3, int8: 660.6, memGB: 24, memTBs: 1.008, ratio: 64, scale: 64, basis: basisArch, src: srcAda},
	{name: "GeForce RTX 40 (Ada)", keys: []string{"GEFORCE RTX 40*"}, cc: "8.9", ratio: 64, scale: 64, basis: basisArch},
	{name: "GeForce RTX 3090", keys: []string{"GEFORCE RTX 3090"}, cc: "8.6", fp64: 0.556, fp32: 35.6, tf32: 35.6, bf16: 71.2, int8: 284.7, memGB: 24, memTBs: 0.936, ratio: 64, scale: 64, basis: basisArch, src: srcRTXBlackwell},
	{name: "GeForce RTX 30 (Ampere)", keys: []string{"GEFORCE RTX 30*"}, cc: "8.6", ratio: 64, scale: 64, basis: basisArch},
}

// lookupGPU finds the table row for a DCGM/NVML GPU name ("NVIDIA H100 80GB
// HBM3", "Tesla V100-SXM2-32GB", "NVIDIA L4-3Q"). Names are compared as
// upper-case tokens split on spaces and dashes, so "A10" matches "NVIDIA A10"
// but not "A100" or "A10G", and "L4" matches the vGPU slice "L4-3Q". A key
// ending in "*" matches a token prefix ("GEFORCE RTX 50*": "... RTX 5080").
func lookupGPU(name string) (*gpuSpec, bool) {
	n := " " + strings.Join(strings.FieldsFunc(strings.ToUpper(name), func(r rune) bool {
		return r == ' ' || r == '-' || r == '_' || r == '/'
	}), " ") + " "
	for i := range gpuTable {
		for _, k := range gpuTable[i].keys {
			pat := " " + k + " "
			if p, ok := strings.CutSuffix(k, "*"); ok {
				pat = " " + p
			}
			if strings.Contains(n, pat) {
				return &gpuTable[i], true
			}
		}
	}
	return nil, false
}

// writeGPUTable prints the reference as the markdown table in README.md.
func writeGPUTable(w io.Writer) error {
	var b strings.Builder
	fmt.Fprintln(&b, "| GPU | AWS | CC | FP64 | FP64 TC | FP32 | TF32 | BF16/FP16 | FP8 | FP4 | INT8 | FP32:FP64 | Memory | `fp64_active` scale |")
	fmt.Fprintln(&b, "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
	for _, g := range gpuTable {
		if g.fp32 == 0 {
			continue
		}
		scale := g.basis
		if g.scale > 0 {
			scale = fmt.Sprintf("%g (%s)", g.scale, g.basis)
		}
		mem := ""
		if g.memGB > 0 {
			mem = fmt.Sprintf("%g GB, %g TB/s", g.memGB, g.memTBs)
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | 1:%g | %s | %s |\n",
			g.name, g.aws, g.cc, rate(g.fp64), rate(g.fp64T), rate(g.fp32), rate(g.tf32), rate(g.bf16), rate(g.fp8), rate(g.fp4), rate(g.int8), g.ratio, mem, scale)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

func rate(v float64) string {
	if v == 0 {
		return "–"
	}
	return fmt.Sprintf("%g", v)
}
