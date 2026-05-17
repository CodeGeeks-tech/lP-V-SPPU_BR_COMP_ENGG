/*
 * Experiment 07: Matrix Multiplication using CUDA C
 * 
 * Description: This program multiplies two matrices using CUDA GPU programming.
 * It compares CPU (sequential) and GPU (parallel) performance.
 * 
 * Environment: Google Colab
 * Compile: !nvcc matrix_mul.cu -o matrix_mul
 * Run: !./matrix_mul
 */

#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

using namespace std;

// =================== CUDA Kernel: Matrix Multiplication ===================
// Each thread computes ONE element of the result matrix
__global__ void matrixMul(int* A, int* B, int* C, int N) {
    // Calculate row and column index for this thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread computes C[row][col]
    if (row < N && col < N) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
            // A[row][k] * B[k][col]
            // Using 1D array: A[row * N + k] * B[k * N + col]
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// =================== CPU Matrix Multiplication (Sequential) ===================
void matrixMul_CPU(int* A, int* B, int* C, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int sum = 0;
            for (int k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// =================== Print Matrix ===================
void printMatrix(int* mat, int N, int limit = 5) {
    int printSize = min(N, limit);
    for (int i = 0; i < printSize; i++) {
        for (int j = 0; j < printSize; j++) {
            cout << mat[i * N + j] << "\t";
        }
        if (N > limit) cout << "...";
        cout << endl;
    }
    if (N > limit) cout << "..." << endl;
}

// =================== Verify Results ===================
bool verify(int* cpu_result, int* gpu_result, int N) {
    for (int i = 0; i < N * N; i++) {
        if (cpu_result[i] != gpu_result[i]) {
            return false;
        }
    }
    return true;
}

// =================== Main Function ===================
int main() {
    // Matrix size (N x N)
    int N = 512;
    
    cout << "========================================" << endl;
    cout << " CUDA Matrix Multiplication" << endl;
    cout << "========================================" << endl;
    cout << "Matrix Size: " << N << " x " << N << endl;

    int size = N * N * sizeof(int);

    // ---- Allocate Host Memory ----
    int* h_A = new int[N * N];
    int* h_B = new int[N * N];
    int* h_C_cpu = new int[N * N];
    int* h_C_gpu = new int[N * N];

    // ---- Initialize Matrices with Random Values ----
    srand(time(0));
    for (int i = 0; i < N * N; i++) {
        h_A[i] = rand() % 10;  // Small values to avoid overflow
        h_B[i] = rand() % 10;
    }

    cout << "\nMatrix A (first 5x5):" << endl;
    printMatrix(h_A, N);
    cout << "\nMatrix B (first 5x5):" << endl;
    printMatrix(h_B, N);

    // =================== CPU Multiplication ===================
    clock_t cpu_start = clock();
    matrixMul_CPU(h_A, h_B, h_C_cpu, N);
    clock_t cpu_end = clock();
    double cpu_time = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000;

    cout << "\n--- CPU (Sequential) ---" << endl;
    cout << "Result C (first 5x5):" << endl;
    printMatrix(h_C_cpu, N);
    cout << "CPU Time: " << cpu_time << " ms" << endl;

    // =================== GPU Multiplication ===================

    // ---- Step 1: Allocate Device Memory ----
    int* d_A;
    int* d_B;
    int* d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    // ---- Step 2: Copy Data from Host to Device ----
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // ---- Step 3: Configure Grid and Block Dimensions ----
    // Using 2D grid and 2D blocks for matrix operations
    int BLOCK_SIZE = 16;  // 16x16 = 256 threads per block
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocksPerGrid(
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    cout << "\n--- GPU (CUDA) ---" << endl;
    cout << "Block Size: " << BLOCK_SIZE << "x" << BLOCK_SIZE << endl;
    cout << "Grid Size: " << blocksPerGrid.x << "x" << blocksPerGrid.y << endl;

    // ---- Step 4: Launch Kernel ----
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    matrixMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);

    // ---- Step 5: Copy Result from Device to Host ----
    cudaMemcpy(h_C_gpu, d_C, size, cudaMemcpyDeviceToHost);

    cout << "Result C (first 5x5):" << endl;
    printMatrix(h_C_gpu, N);
    cout << "GPU Time: " << gpu_time << " ms" << endl;

    // =================== Verification ===================
    bool correct = verify(h_C_cpu, h_C_gpu, N);
    cout << "\nVerification: " << (correct ? "PASSED" : "FAILED") << endl;

    // =================== Performance Comparison ===================
    cout << "\n========================================" << endl;
    cout << " Performance Comparison" << endl;
    cout << "========================================" << endl;
    cout << "CPU Time: " << cpu_time << " ms" << endl;
    cout << "GPU Time: " << gpu_time << " ms" << endl;
    if (gpu_time > 0) {
        cout << "Speedup:  " << cpu_time / gpu_time << "x" << endl;
    }

    // ---- Step 6: Free Memory ----
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_cpu;
    delete[] h_C_gpu;

    cout << "\n========================================" << endl;
    cout << " Matrix Multiplication Completed!" << endl;
    cout << "========================================" << endl;

    return 0;
}
