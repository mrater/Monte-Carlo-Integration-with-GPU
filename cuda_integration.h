#ifndef CUDA_INTEGRATION_H
#define CUDA_INTEGRATION_H

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <chrono>
#define MAX_DIMENSION 32000

typedef double (*pointFunction_t)(const double *, const double *, const int &);

#define ASSERT_DIMENSIONS(dim) if (dim < 1 or dim > MAX_DIMENSION) { throw std::invalid_argument("Dimension must be between 1 and " + std::to_string(MAX_DIMENSION) + ".");}





__global__ void integrateLinearGPU(double a, double b, double left, double right, uint64_t seed, uint32_t samples, double *results);
__global__ void integrateGPUHighDim(const double *coeffs, int dim, double left, double right, uint64_t seed, uint32_t samples, double *results);

struct IntegrationResult {
    double integralValue;
    double errorEstimate;
    std::chrono::duration<double> computationTime;
    unsigned int samplesUsed;
};

IntegrationResult integrateLinearCUDA(double a, double b, double left, double right, uint32_t totalSamples);
IntegrationResult integrateLinearCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples);
IntegrationResult integrateSinMultiplicationCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples);
IntegrationResult integrateExpMinusSumCUDA(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples);

#endif // CUDA_INTEGRATION_H