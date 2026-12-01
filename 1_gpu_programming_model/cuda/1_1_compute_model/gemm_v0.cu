#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <iostream>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t error = (call);                                              \
    if (error != cudaSuccess) {                                               \
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error)); \
        return 1;                                                            \
    }                                                                        \
} while (0)

// C = A * B，三个矩阵都使用行主序存储。
__global__ void matmul(const float* A, const float* B, float* C,
                       int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main() {
    const int M = 2, K = 3, N = 2;

    // A = [1 2 3]    B = [1 2]    C = [22 28]
    //     [4 5 6]        [3 4]        [49 64]
    //                    [5 6]
    float hA[M * K] = {1, 2, 3, 4, 5, 6};
    float hB[K * N] = {1, 2, 3, 4, 5, 6};
    float hC[M * N] = {};

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, sizeof(hA)));
    CUDA_CHECK(cudaMalloc(&dB, sizeof(hB)));
    CUDA_CHECK(cudaMalloc(&dC, sizeof(hC)));

    CUDA_CHECK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);
    matmul<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC, dC, sizeof(hC), cudaMemcpyDeviceToHost));

    std::cout << "C = A * B:\n";
    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            std::cout << hC[row * N + col] << ' ';
        }
        std::cout << '\n';
    }

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;
}
