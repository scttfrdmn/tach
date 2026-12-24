// fma: saturate the scalar FP64 (or FP32) FMA pipe for N seconds and print
// the achieved rate. Build: nvcc -O3 -arch=native -o fma fma.cu
// Usage: fma fp64|fp32 seconds
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define CHECK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err_)); exit(1); } } while (0)
template <typename T>
__global__ void k(T *out, int iters, T a, T b) {
  T x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
  for (int i = 0; i < iters; i++) {
    x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);
    x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}
template <typename T>
void run(const char *name, double seconds) {
  int dev; cudaDeviceProp p; CHECK(cudaGetDevice(&dev)); CHECK(cudaGetDeviceProperties(&p, dev));
  int threads = 256, blocks = p.multiProcessorCount * 16, iters = 1 << 16;
  T *out; CHECK(cudaMalloc(&out, sizeof(T) * threads * blocks));
  cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
  double flops = 0, ms_total = 0;
  while (ms_total < seconds * 1000) {
    cudaEventRecord(s);
    k<T><<<blocks, threads>>>(out, iters, (T)0.999999, (T)1e-7);
    cudaEventRecord(e); CHECK(cudaEventSynchronize(e));
    float ms; cudaEventElapsedTime(&ms, s, e); ms_total += ms;
    flops += 2.0 * 8 * iters * (double)threads * blocks;
  }
  printf("dtype=%s gpu=\"%s\" seconds=%.2f tflops=%.3f\n", name, p.name, ms_total / 1000, flops / (ms_total / 1000) / 1e12);
}
int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: fma fp64|fp32 seconds\n"); return 2; }
  double secs = atof(argv[2]);
  if (!strcmp(argv[1], "fp64")) run<double>("fp64", secs); else run<float>("fp32", secs);
  return 0;
}
