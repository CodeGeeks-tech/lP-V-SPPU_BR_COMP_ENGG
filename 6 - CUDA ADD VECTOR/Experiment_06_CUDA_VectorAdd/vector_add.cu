/*
 * Experiment 06: Addition of Two Large Vectors using CUDA
 * 
 * Description: This program adds two large vectors using CUDA GPU programming.
 * It compares CPU (sequential) and GPU (parallel) performance.
 * 
 * Environment: Google Colab
 * Compile: !nvcc vector_add.cu -o vector_add
 * Run: !./vector_add
 */

#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

using namespace std;

// =================== CUDA Kernel: Vector Addition ===================
// This function runs on the GPU
// __global__ keyword indicates this is a CUDA kernel
__global__ void vectorAdd(int* A, int* B, int* C, int n) {
    // Calculate global thread ID
    // blockIdx.x  = current block index
    // blockDim.x  = number of threads per block
    // threadIdx.x = current thread index within the block
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread adds one element
    // Check bounds to avoid accessing invalid memory
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

// =================== CPU Vector Addition (Sequential) ===================
void vectorAdd_CPU(int* A, int* B, int* C, int n) {
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

// =================== Verify Results ===================
bool verify(int* cpu_result, int* gpu_result, int n) {
    for (int i = 0; i < n; i++) {
        if (cpu_result[i] != gpu_result[i]) {
            return false;
        }
    }
    return true;
}

// =================== Main Function ===================
int main() {
    // Vector size
    int n = 1000000;  // 1 million elements
    
    cout << "========================================" << endl;
    cout << " CUDA Vector Addition" << endl;
    cout << "========================================" << endl;
    cout << "Vector Size: " << n << " elements" << endl;

    // ---- Allocate Host (CPU) Memory ----
    int* h_A = new int[n];  // Host vector A
    int* h_B = new int[n];  // Host vector B
    int* h_C_cpu = new int[n];  // CPU result
    int* h_C_gpu = new int[n];  // GPU result (copied back)

    // ---- Initialize Vectors with Random Values ----
    srand(time(0));
    for (int i = 0; i < n; i++) {
        h_A[i] = rand() % 1000;
        h_B[i] = rand() % 1000;
    }

    // Print first 10 elements
    cout << "\nFirst 10 elements of A: ";
    for (int i = 0; i < 10; i++) cout << h_A[i] << " ";
    cout << endl;
    
    cout << "First 10 elements of B: ";
    for (int i = 0; i < 10; i++) cout << h_B[i] << " ";
    cout << endl;

    // =================== CPU Addition ===================
    clock_t cpu_start = clock();
    vectorAdd_CPU(h_A, h_B, h_C_cpu, n);
    clock_t cpu_end = clock();
    double cpu_time = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000;

    cout << "\n--- CPU (Sequential) ---" << endl;
    cout << "First 10 results: ";
    for (int i = 0; i < 10; i++) cout << h_C_cpu[i] << " ";
    cout << endl;
    cout << "CPU Time: " << cpu_time << " ms" << endl;

    // =================== GPU Addition ===================
    
    // ---- Step 1: Allocate Device (GPU) Memory ----
    int* d_A;  // Device vector A
    int* d_B;  // Device vector B
    int* d_C;  // Device result C
    
    int size = n * sizeof(int);
    
    cudaMalloc(&d_A, size);  // Allocate GPU memory for A
    cudaMalloc(&d_B, size);  // Allocate GPU memory for B
    cudaMalloc(&d_C, size);  // Allocate GPU memory for C

    // ---- Step 2: Copy Data from Host to Device ----
    // cudaMemcpyHostToDevice = copy from CPU RAM to GPU RAM
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // ---- Step 3: Configure and Launch Kernel ----
    int threadsPerBlock = 256;  // Each block has 256 threads
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;  // Calculate blocks needed
    
    cout << "\n--- GPU (CUDA) ---" << endl;
    cout << "Threads per Block: " << threadsPerBlock << endl;
    cout << "Blocks per Grid: " << blocksPerGrid << endl;

    // Time the GPU execution
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    
    // Launch the kernel!
    // <<<blocksPerGrid, threadsPerBlock>>> is the execution configuration
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, n);
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);

    // ---- Step 4: Copy Result from Device to Host ----
    // cudaMemcpyDeviceToHost = copy from GPU RAM to CPU RAM
    cudaMemcpy(h_C_gpu, d_C, size, cudaMemcpyDeviceToHost);

    cout << "First 10 results: ";
    for (int i = 0; i < 10; i++) cout << h_C_gpu[i] << " ";
    cout << endl;
    cout << "GPU Time: " << gpu_time << " ms" << endl;

    // =================== Verification ===================
    bool correct = verify(h_C_cpu, h_C_gpu, n);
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

    // ---- Step 5: Free Memory ----
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_cpu;
    delete[] h_C_gpu;

    cout << "\n========================================" << endl;
    cout << " Vector Addition Completed!" << endl;
    cout << "========================================" << endl;

    return 0;
}
