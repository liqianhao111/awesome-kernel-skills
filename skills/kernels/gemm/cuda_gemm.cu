#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// Deliberately simple baseline: one CUDA thread computes one output element.
// This is intended for learning and correctness comparison, not high performance.
__global__ void naive_gemm_fp16_kernel(
    const __half* A,
    const __half* B,
    __half* C,
    int64_t M,
    int64_t N,
    int64_t K) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (row >= M || col >= N) {
    return;
  }

  float acc = 0.0f;
  for (int64_t k = 0; k < K; ++k) {
    const float a = __half2float(A[row * K + k]);
    const float b = __half2float(B[k * N + col]);
    acc = fmaf(a, b, acc);
  }
  C[row * N + col] = __float2half(acc);
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
  TORCH_CHECK(A.device() == B.device(), "A and B must be on the same CUDA device");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be rank-2 matrices");
  TORCH_CHECK(A.scalar_type() == at::kHalf && B.scalar_type() == at::kHalf,
              "the baseline CUDA GEMM supports float16 tensors only");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous(),
              "A and B must be contiguous");
  TORCH_CHECK(A.size(1) == B.size(0), "A and B have incompatible GEMM dimensions");
  TORCH_CHECK(A.size(0) > 0 && B.size(1) > 0 && A.size(1) > 0,
              "matrix dimensions must be positive");

  const int64_t M = A.size(0);
  const int64_t K = A.size(1);
  const int64_t N = B.size(1);
  c10::cuda::CUDAGuard device_guard(A.device());

  auto C = torch::empty({M, N}, A.options());
  constexpr int threads = 16;
  const dim3 block(threads, threads);
  const dim3 grid(
      static_cast<unsigned int>((N + threads - 1) / threads),
      static_cast<unsigned int>((M + threads - 1) / threads));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  naive_gemm_fp16_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __half*>(A.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(B.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(C.data_ptr<at::Half>()),
      M,
      N,
      K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("matmul", &matmul_cuda, "Naive FP16 CUDA GEMM baseline");
}
