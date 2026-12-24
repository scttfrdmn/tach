#!/usr/bin/env python3
# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""Steady square-matmul load for tach validation (issues #10, #11, #13, #93).

Runs C = A @ B in a loop for --seconds and prints the achieved rate
(2*n^3 operations per matmul, as TFLOPS or TOPS) with Unix-epoch start/end
timestamps for aligning against the tach CSV.

  python3 matmul.py --dtype fp64|fp32|tf32|bf16|fp16|fp8|int8 --seconds 60

  fp32   FP32 pipes: TF32 is switched off explicitly
  tf32   FP32 inputs on the tensor cores (TF32)
  bf16   BF16 tensor cores, FP32 accumulate
  fp16   FP16 tensor cores, FP32 accumulate; --fp16-accumulate asks cuBLAS
         for FP16 accumulate (full rate on GeForce parts, PyTorch >= 2.7)
  fp8    E4M3 x E4M3 -> BF16 via torch._scaled_mm (sm_89 and later)
  int8   INT8 x INT8 -> INT32 via torch._int_mm

cuBLAS reads its own environment, so FP64 emulation can be switched on for
an fp64 run without changes here (see the cuBLAS documentation for the
emulation controls of the installed CUDA version).
"""

import argparse
import os
import sys
import time

DTYPES = ("fp64", "fp32", "tf32", "bf16", "fp16", "fp8", "int8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dtype", choices=DTYPES, default="bf16")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--size", type=int, default=8192, help="matrix dimension n")
    ap.add_argument("--device", default="cuda", help="torch device (default cuda)")
    ap.add_argument("--warmup", type=int, default=3, help="untimed matmuls before the loop")
    ap.add_argument(
        "--fp16-accumulate",
        action="store_true",
        help="fp16 only: allow cuBLAS FP16 accumulation",
    )
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print(
            "matmul.py: PyTorch is not installed. Install it with:\n"
            "  python3 -m pip install torch\n"
            "(in a venv on systems with an externally managed Python:\n"
            "  python3 -m venv ~/tach-venv && ~/tach-venv/bin/pip install torch)",
            file=sys.stderr,
        )
        sys.exit(2)

    if not torch.cuda.is_available():
        print("matmul.py: torch.cuda.is_available() is False", file=sys.stderr)
        sys.exit(1)

    m = torch.backends.cuda.matmul
    m.allow_tf32 = args.dtype == "tf32"
    torch.backends.cudnn.allow_tf32 = args.dtype == "tf32"
    if args.fp16_accumulate:
        if args.dtype != "fp16":
            ap.error("--fp16-accumulate applies to --dtype fp16 only")
        if not hasattr(m, "allow_fp16_accumulation"):
            print("matmul.py: this PyTorch has no allow_fp16_accumulation", file=sys.stderr)
            sys.exit(1)
        m.allow_fp16_accumulation = True

    n = args.size
    dev = args.device
    if args.dtype == "fp8":
        if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
            print("matmul.py: this PyTorch has no FP8 matmul", file=sys.stderr)
            sys.exit(1)
        a = torch.randn(n, n, device=dev).to(torch.float8_e4m3fn)
        # _scaled_mm wants the second operand column-major.
        b = torch.randn(n, n, device=dev).to(torch.float8_e4m3fn).t().contiguous().t()
        one = torch.tensor(1.0, device=dev)

        def mm():
            return torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)

    elif args.dtype == "int8":
        a = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
        b = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)

        def mm():
            return torch._int_mm(a, b)

    else:
        dtype = {
            "fp64": torch.float64,
            "fp32": torch.float32,
            "tf32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[args.dtype]
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        c = torch.empty(n, n, device=dev, dtype=dtype)

        def mm():
            return torch.matmul(a, b, out=c)

    emulation = {k: v for k, v in os.environ.items() if k.startswith("CUBLAS")}
    print(
        "dtype=%s size=%d device=%s gpu=\"%s\" torch=%s cuda=%s "
        "allow_tf32.matmul=%s allow_tf32.cudnn=%s fp16_accumulate=%s cublas_env=%s"
        % (
            args.dtype,
            n,
            dev,
            torch.cuda.get_device_name(),
            torch.__version__,
            torch.version.cuda,
            m.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            getattr(m, "allow_fp16_accumulation", "n/a"),
            ",".join("%s=%s" % kv for kv in sorted(emulation.items())) or "none",
        ),
        flush=True,
    )

    for _ in range(args.warmup):
        mm()
    torch.cuda.synchronize()

    ops_per = 2.0 * n ** 3
    iters = 0
    wall_start = time.time()
    t0 = time.perf_counter()
    while True:
        mm()
        torch.cuda.synchronize()
        iters += 1
        elapsed = time.perf_counter() - t0
        if elapsed >= args.seconds:
            break
    wall_end = time.time()

    rate = ops_per * iters / elapsed / 1e12
    unit = "tops" if args.dtype == "int8" else "tflops"
    print(
        "dtype=%s size=%d iters=%d seconds=%.3f %s=%.3f start=%.6f end=%.6f"
        % (args.dtype, n, iters, elapsed, unit, rate, wall_start, wall_end),
        flush=True,
    )


if __name__ == "__main__":
    main()
