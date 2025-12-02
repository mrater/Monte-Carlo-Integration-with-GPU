#include "cuda_integration.h"
#include "gpu_functions.h"
#include <chrono>

__device__ double GPUFunctions::linearFunction(double a, double b, double x) {
    // return a * x + b; //example: (2, 1, x) => 2x + 1
    double coeffs[2] = {a, b};
    double xT[1] = {x};
    return GPUFunctions::linearFunctionHighDimension(coeffs, xT, 1);
}

__device__ double GPUFunctions::linearFunctionHighDimension(const double coeffs[], const double x[], const int &n) {
    double result = 0.0;
    for (int i = 0; i < n; i++) {
        result += coeffs[i] * x[i];
    }
    result += coeffs[n]; //bias
    return result;
}

__device__ double GPUFunctions::expToThePowerOfMinusSum(const double coeffs[], const double x[], const int &n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += x[i] * coeffs[i];
    }
    return exp(-sum);
}

// coeffs are not used here, but kept for consistency
__device__ double GPUFunctions::multiplicationInSine(const double coeffs[], const double x[], const int &n) {
    double prod = 1.0;
    for (int i = 0; i < n; i++) {
        prod *= sin(x[i]);
    }
    return prod;
}


__device__ pointFunction_t dPointFunctionLinear = GPUFunctions::linearFunctionHighDimension;
__device__ pointFunction_t dPointFunctionExpMinusSum = GPUFunctions::expToThePowerOfMinusSum;
__device__ pointFunction_t dPointFunctionMultiplicationInSine = GPUFunctions::multiplicationInSine;


__global__ void integrateGPUHighDim(const double *coeffs, int dim, double *left, double *right, uint64_t seed, uint32_t samples, double *results, pointFunction_t function){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    curandState state;
    curand_init(seed, idx, 0, &state);
    

    double sum = 0.0;
    double x[MAX_DIMENSION];
    for (uint32_t i = 0; i < samples; i++) {
        for (int d = 0; d < dim; d++) {
            x[d] = curand_uniform(&state) * (right[d] - left[d]) + left[d];
        }

        double y = function(coeffs, x, dim);
        sum += y;
    }
    // F = a/N* sum(f(Xi)), a = (x1 - x0)(y1 - y0)...
    double a = 1.0;
    for (int d = 0; d < dim; d++) {
        a *= (right[d] - left[d]);
    }
    results[idx] = a * sum / (double)samples;
}


IntegrationResult integrateCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, GPUFunctions::PointFunctionType functionType) {
    ASSERT_DIMENSIONS(dim);

    const int threadsPerBlock = 64;
    const int blocks = (totalSamples + threadsPerBlock - 1) / threadsPerBlock;
    const int samplesPerThread = (totalSamples + blocks * threadsPerBlock - 1) / (blocks * threadsPerBlock);

    double *d_coeffs, *d_left, *d_right;
    cudaMalloc(&d_coeffs, (dim + 1) * sizeof(double));
    cudaMalloc(&d_left, dim * sizeof(double));
    cudaMalloc(&d_right, dim * sizeof(double));

    cudaMemcpy(d_coeffs, coeffs, (dim + 1) * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_left, left, dim * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_right, right, dim * sizeof(double), cudaMemcpyHostToDevice);

    double *d_results;
    cudaMalloc(&d_results, blocks * threadsPerBlock * sizeof(double));

    pointFunction_t h_function;
    switch (functionType) {
        case GPUFunctions::LINEAR_HIGH_DIMENSION:
            cudaMemcpyFromSymbol(&h_function, dPointFunctionLinear, sizeof(pointFunction_t));
            break;
        case GPUFunctions::EXP_MINUS_SUM:
            cudaMemcpyFromSymbol(&h_function, dPointFunctionExpMinusSum, sizeof(pointFunction_t));
            break;
        case GPUFunctions::MULTIPLICATION_IN_SINE:
            cudaMemcpyFromSymbol(&h_function, dPointFunctionMultiplicationInSine, sizeof(pointFunction_t));
            break;
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    int seed = time(NULL);
    integrateGPUHighDim<<<blocks, threadsPerBlock>>>(d_coeffs, dim, d_left, d_right, seed, samplesPerThread, d_results, h_function);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> computationTime = end - start;
    
    
    
    double *h_results = new double[blocks * threadsPerBlock];
    cudaMemcpy(h_results, d_results, blocks * threadsPerBlock * sizeof(double), cudaMemcpyDeviceToHost);
    
    double integralValue = 0.0;
    for (int i = 0; i < blocks * threadsPerBlock; i++) {
        integralValue += h_results[i];
    }
    integralValue /= (blocks * threadsPerBlock);
    
    cudaFree(d_coeffs);
    cudaFree(d_left);
    cudaFree(d_right);
    cudaFree(d_results);
    delete[] h_results;
    
    IntegrationResult result;
    result.integralValue = integralValue;
    result.errorEstimate = 1.0 / sqrt((double)totalSamples); //simple error estimate
    result.computationTime = computationTime;
    const int samplesUsed = blocks * threadsPerBlock * samplesPerThread;
    result.samplesUsed = samplesUsed;
    return result;
}

IntegrationResult integrateLinearCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples) {
    return integrateCUDA(coeffs, dim, left, right, totalSamples, GPUFunctions::LINEAR_HIGH_DIMENSION);
}

IntegrationResult integrateSinMultiplicationCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples) {
    return integrateCUDA(coeffs, dim, left, right, totalSamples, GPUFunctions::MULTIPLICATION_IN_SINE);
}

IntegrationResult integrateExpMinusSumCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples) {
    return integrateCUDA(coeffs, dim, left, right, totalSamples, GPUFunctions::EXP_MINUS_SUM);
}


#pragma region old

IntegrationResult integrateLinearCUDA(double a, double b, double left, double right, uint32_t totalSamples) {
    const int threadsPerBlock = 1024;
    const int blocks = (totalSamples + threadsPerBlock - 1) / threadsPerBlock; // each block has some threads
    const int samplesPerThread = (totalSamples + blocks * threadsPerBlock - 1) / (blocks * threadsPerBlock);

    double *d_results;
    cudaMalloc(&d_results, blocks * threadsPerBlock * sizeof(double));

    integrateLinearGPU<<<blocks, threadsPerBlock>>>(a, b, left, right, time(NULL), samplesPerThread, d_results);

    double *h_results = new double[blocks * threadsPerBlock];
    cudaMemcpy(h_results, d_results, blocks * threadsPerBlock * sizeof(double), cudaMemcpyDeviceToHost);

    double integralValue = 0.0;
    for (int i = 0; i < blocks * threadsPerBlock; i++) {
        integralValue += h_results[i];
    }
    integralValue /= (blocks * threadsPerBlock);

    cudaFree(d_results);
    delete[] h_results;

    IntegrationResult result;
    result.integralValue = integralValue;
    return result;
}


__global__ void integrateLinearGPU(double a, double b, double left, double right, uint64_t seed, uint32_t samples, double *results){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    curandState state;
    curand_init(seed, idx, 0, &state);

    double sum = 0.0;
    for (uint32_t i = 0; i < samples; i++) {
        double x = curand_uniform(&state) * (right - left) + left;
        double y = GPUFunctions::linearFunction(a, b, x);
        sum += y; 
    }
    results[idx] = sum / samples * (right - left);
}

#pragma endregion old