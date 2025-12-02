#pragma once
#include "cuda_integration.h"
#include "cpu_integration.h"
#include <iostream>
#include <iomanip>

#ifdef DEBUG
#define PRINT_DEBUG(x) std::cerr << x << std::endl;
#else
#define PRINT_DEBUG(x) ;
#endif
typedef std::chrono::milliseconds ms;
typedef std::chrono::nanoseconds ns;

void printForCSV(double gpuTimeMS, double cpuTimeMS, double cpuParallelTimeMS){
    std::cout << std::fixed << std::setprecision(4);
    // std::cout << gpuTimeMS << ", " << cpuTimeMS << ", " << cpuParallelTimeMS << "\n";
    std::cout << gpuTimeMS << "\n";
}
int main(int argc, char** argv){
    int dim;
    PRINT_DEBUG("Enter dimension: ");
    std::cin >> dim;

    double* coeffs = new double[dim + 1];
    double* left = new double[dim];
    double* right = new double[dim];

    uint32_t samples;

    PRINT_DEBUG("Enter coefficients (last is bias): ");
    
    for(int i = 0; i <= dim; i++){
        std::cin >> coeffs[i];
    }

    PRINT_DEBUG("Enter left bound:");
    std::cin >> left[0];
    PRINT_DEBUG("Enter right bound:");
    std::cin >> right[0];

    PRINT_DEBUG("Enter number of samples: ");
    std::cin >> samples;
    
    std::fill(left, left + dim, left[0]);
    std::fill(right, right + dim, right[0]);
    IntegrationResult result = integrateLinearCUDA(coeffs, dim, left, right, samples);

    // double gpuTimeMs = result.computationTime.count() * 1000.0;
    // PRINT_DEBUG("Val, Error, Time\n");

    // asm volatile("mfence" ::: "memory");

    // IntegrationResult resultCPU = integrateCPUHighDimLinear(coeffs, dim, left, right, samples, SEQUENTIAL);
    // PRINT_DEBUG("CPU Val, Error, Time\n");


    // asm volatile("mfence" ::: "memory");

    // IntegrationResult resultCPUParallel = integrateCPUHighDimLinear(coeffs, dim, left, right, samples, PARALLEL);
    // PRINT_DEBUG("CPU Parallel Val, Error, Time\n");
    // double cpuParallelTimeMs = resultCPUParallel.computationTime.count() * 1000.0;
    // // std::cout << resultCPUParallel.integralValue << ", " << resultCPUParallel.errorEstimate << ", " << cpuParallelTimeMs << "\n";

    // printForCSV(gpuTimeMs, resultCPU.computationTime.count() * 1000.0, cpuParallelTimeMs);

    std::cout << result.computationTime.count() * 1000.0 << "\n";
}