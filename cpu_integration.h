#include <cmath>
#include "gpu_functions.h"
#include "cuda_integration.h"
#include <thread>
#include <chrono>
#include <random>      // mt19937_64, uniform_real_distribution
#include <thread>      // std::thread, hardware_concurrency

enum CPUCalculationMode {
    SEQUENTIAL,
    PARALLEL
};

class CPUFunctions {
public:
    static double linearFunction(const double coeffs[], const double x[], const int &n);;
    static double expToThePowerOfMinusSum(const double coeffs[], const double x[], const int &n);
    static double multiplicationInSine(const double coeffs[], const double x[], const int &n);
};

double integrateCPUHighDim(const double *coeffs, int dim, double *left, double *right, uint64_t seed, uint32_t samples, pointFunction_t function);
void integrateCPUHighDimPart(const double *coeffs, int dim, double *left, double *right, double *result, const uint32_t &samples, const uint64_t &seed, pointFunction_t function);
IntegrationResult integreateSequentialHighDim(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, pointFunction_t function);
IntegrationResult integrateParallelHighDim(const double *coeffs, int dim, double *left, double *right, const uint32_t &totalSamples, pointFunction_t function);
IntegrationResult integrateCPUHighDim(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode, pointFunction_t function);
IntegrationResult integrateCPUHighDimLinear(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode);
IntegrationResult integrateCPUHighDimExpMinusSum(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode);
IntegrationResult integrateCPUHighDimMultiplicationInSine(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode);
IntegrationResult integrateLinearCPU(double *coeffs, int dim, double *left, double *right, uint32_t totalSamples);

IntegrationResult integrateCPUHighDimWrapper(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode, pointFunction_t function);
