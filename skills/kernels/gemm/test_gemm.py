"""GEMM correctness + multi-size performance benchmark.

Supports the optimize-loop workflow:
  python test_gemm.py                         # human-readable output
  python test_gemm.py --json                  # structured JSON for logging
  python test_gemm.py --sizes 128,256,512     # compare all implementations at these sizes
  python test_gemm.py --no-cuda-extension     # skip compiling the optional CUDA baseline

The hand-written CUDA baseline is intentionally naive and is benchmarked only
through size 512 to avoid impractically long runs. Use --sizes 128,256,512 to
compare CUDA, Triton, and torch.matmul on the same shapes.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "triton_template", Path(__file__).resolve().parent / "triton_template.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
triton_matmul = _mod.matmul

BENCH_SIZES = [1024, 2048, 4096, 8192]
DEFAULT_CORRECTNESS_SHAPES = [
    (31, 47, 19),
    (128, 128, 128),
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
]
CUDA_MAX_CORRECTNESS_WORK = 16_777_216
CUDA_MAX_BENCH_SIZE = 512


def load_cuda_extension():
    """Build and load the optional PyTorch C++/CUDA extension."""
    if not torch.cuda.is_available():
        return None, "no CUDA GPU is available to this PyTorch environment"
    if getattr(torch.version, "hip", None) is not None:
        return None, "the hand-written extension is NVIDIA CUDA-only"

    try:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if CUDA_HOME is None:
            return None, "CUDA_HOME/nvcc was not found; install a compatible CUDA Toolkit"

        source = Path(__file__).resolve().parent / "cuda_gemm.cu"
        extension = load(
            name="awesome_kernel_skills_gemm_cuda",
            sources=[str(source)],
            extra_cflags=["-O2"],
            extra_cuda_cflags=["-O2"],
            with_cuda=True,
            verbose=os.environ.get("GEMM_CUDA_VERBOSE", "0") == "1",
        )
        return extension.matmul, None
    except Exception as exc:  # Keep Triton/cuBLAS tests usable if CUDA build setup is absent.
        message = " ".join(str(exc).split())
        return None, message[:1200]


def test_correctness(dtype=torch.float16, sizes=None, cuda_matmul=None):
    if sizes is None:
        sizes = DEFAULT_CORRECTNESS_SHAPES

    results = []
    for M, N, K in sizes:
        A = torch.randn(M, K, device="cuda", dtype=dtype)
        B = torch.randn(K, N, device="cuda", dtype=dtype)
        ref = torch.matmul(A, B)

        implementations = [("triton", triton_matmul)]
        if cuda_matmul is not None and M * N * K <= CUDA_MAX_CORRECTNESS_WORK:
            implementations.append(("cuda", cuda_matmul))

        for name, implementation in implementations:
            try:
                out = implementation(A, B)
                atol = 1e-1 if dtype == torch.float16 else 5e-2
                rtol = 1e-1 if dtype == torch.float16 else 5e-2
                ok = torch.allclose(out, ref, atol=atol, rtol=rtol)
                max_diff = (out - ref).abs().max().item()
                results.append({
                    "implementation": name,
                    "shape": f"{M}x{N}x{K}",
                    "correct": ok,
                    "max_diff": max_diff,
                })
                status = "PASS" if ok else "FAIL"
                print(f"  {status} {name:6s} {M}x{N}x{K}: max_diff={max_diff:.6f}")
            except Exception as exc:
                results.append({
                    "implementation": name,
                    "shape": f"{M}x{N}x{K}",
                    "correct": False,
                    "error": str(exc),
                })
                print(f"  FAIL {name:6s} {M}x{N}x{K}: {exc}")

    if cuda_matmul is not None:
        print("  Note: CUDA correctness cases above 16,777,216 multiply-accumulates are skipped.")
    return results


def _benchmark_latency(fn, A, B, n_warmup, n_iter):
    for _ in range(n_warmup):
        fn(A, B)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_iter):
        fn(A, B)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / n_iter  # CUDA event ms -> us per call


def benchmark_one(M, N, K, dtype=torch.float16, cuda_matmul=None):
    A = torch.randn(M, K, device="cuda", dtype=dtype)
    B = torch.randn(K, N, device="cuda", dtype=dtype)

    implementations = {
        "triton": triton_matmul,
        "pytorch": torch.matmul,
    }
    if cuda_matmul is not None and max(M, N, K) <= CUDA_MAX_BENCH_SIZE:
        implementations["cuda"] = cuda_matmul

    results = {"size": f"{M}x{N}x{K}"}
    flops = 2.0 * M * N * K
    for name, implementation in implementations.items():
        if name == "cuda":
            # The naive kernel is intentionally slow; limit its run time.
            n_warmup = 2
            n_iter = 3 if max(M, N, K) > 256 else 10
        else:
            n_warmup = 10
            n_iter = 50

        latency_us = _benchmark_latency(implementation, A, B, n_warmup, n_iter)
        tflops = flops / (latency_us * 1e-6) / 1e12
        results[f"{name}_us"] = round(latency_us, 2)
        results[f"{name}_tflops"] = round(tflops, 3)

    pytorch_tflops = results["pytorch_tflops"]
    for name in ("triton", "cuda"):
        key = f"{name}_tflops"
        results[f"{name}_vs_pytorch"] = (
            round(results[key] / pytorch_tflops, 3) if key in results and pytorch_tflops > 0 else None
        )
    if cuda_matmul is not None and "cuda_us" not in results:
        results["cuda_skipped"] = f"naive CUDA benchmark is limited to dimensions <= {CUDA_MAX_BENCH_SIZE}"
    return results


def benchmark_multi(sizes=None, dtype=torch.float16, cuda_matmul=None):
    if sizes is None:
        sizes = BENCH_SIZES
    results = []
    for s in sizes:
        result = benchmark_one(s, s, s, dtype=dtype, cuda_matmul=cuda_matmul)
        results.append(result)

        cuda_text = (
            f"CUDA {result['cuda_tflops']:7.3f} ({result['cuda_vs_pytorch']:.3f}x)"
            if "cuda_tflops" in result else "CUDA      --"
        )
        print(
            f"  {result['size']:>15s}  {cuda_text}  "
            f"Triton {result['triton_tflops']:7.3f} ({result['triton_vs_pytorch']:.3f}x)  "
            f"PyTorch/cuBLAS {result['pytorch_tflops']:7.3f} TFLOPS"
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print a JSON result summary")
    parser.add_argument(
        "--sizes",
        default=",".join(str(size) for size in BENCH_SIZES),
        help="comma-separated square GEMM sizes (use 128,256,512 to compare all three implementations)",
    )
    parser.add_argument(
        "--no-cuda-extension",
        action="store_true",
        help="skip compiling the optional hand-written CUDA extension",
    )
    parser.add_argument(
        "--require-cuda-extension",
        action="store_true",
        help="fail if the CUDA extension cannot be built",
    )
    args = parser.parse_args()
    try:
        sizes = [int(value) for value in args.sizes.split(",") if value]
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError
    except ValueError:
        parser.error("--sizes must be a comma-separated list of positive integers")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    print(f"=== GEMM CUDA/Triton/cuBLAS Benchmark on {gpu_name} ===\n")

    cuda_matmul = None
    cuda_error = "disabled by --no-cuda-extension" if args.no_cuda_extension else None
    if not args.no_cuda_extension:
        print("Building optional hand-written CUDA extension (first build may take a while)...")
        cuda_matmul, cuda_error = load_cuda_extension()
    if cuda_matmul is not None:
        print("CUDA extension: ready\n")
    else:
        print(f"CUDA extension: unavailable ({cuda_error})\n")

    if not torch.cuda.is_available():
        print("A CUDA-capable PyTorch runtime is required to run GEMM tests.")
        return 1

    print("Correctness:")
    correctness = test_correctness(cuda_matmul=cuda_matmul)
    all_correct = all(result["correct"] for result in correctness)
    print()

    print(f"Benchmark (FP16, sizes: {sizes}; CUDA baseline capped at {CUDA_MAX_BENCH_SIZE}):")
    performances = benchmark_multi(sizes, cuda_matmul=cuda_matmul)
    print()

    triton_ratios = [result["triton_vs_pytorch"] for result in performances]
    avg_ratio = sum(triton_ratios) / len(triton_ratios) if triton_ratios else 0
    result = {
        "kernel": "gemm",
        "gpu": gpu_name,
        "correctness": all_correct,
        "cuda_extension_available": cuda_matmul is not None,
        "cuda_extension_error": cuda_error,
        "benchmarks": performances,
        "avg_triton_vs_pytorch": round(avg_ratio, 3),
        "status": "pass" if all_correct else "fail",
    }

    print(f"Average Triton vs PyTorch/cuBLAS: {avg_ratio:.3f}x")
    print(f"Correctness: {'ALL PASS' if all_correct else 'FAIL'}")

    if args.json:
        print("\n--- JSON ---")
        print(json.dumps(result))

    if args.require_cuda_extension and cuda_matmul is None:
        return 1
    return 0 if all_correct else 1


if __name__ == "__main__":
    sys.exit(main())
