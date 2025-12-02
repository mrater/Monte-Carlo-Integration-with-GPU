#include "cpu_integration.h"


double CPUFunctions::linearFunction(const double coeffs[], const double x[], const int &n) {
    double result = 0.0;
    for (int i = 0; i < n; i++) {
        result += coeffs[i] * x[i];
    }
    result += coeffs[n]; //bias
    return result;
}

double CPUFunctions::expToThePowerOfMinusSum(const double coeffs[], const double x[], const int &n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += x[i] * coeffs[i];
    }
    return exp(-sum);
}

double CPUFunctions::multiplicationInSine(const double coeffs[], const double x[], const int &n) {
    double product = 1.0;
    for (int i = 0; i < n; i++) {
        product *= sin(coeffs[i] * x[i]);
    }
    return product;
}


double integrateCPUHighDim(const double *coeffs, int dim, double *left, double *right, uint64_t seed, uint32_t samples, pointFunction_t function){
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;

    srand(seed);

    double sum = 0.0;
    double x[MAX_DIMENSION];
    for (uint32_t i = 0; i < samples; i++) {
        for (int d = 0; d < dim; d++) {
            x[d] = ((double)rand() / RAND_MAX) * (right[d] - left[d]) + left[d];
        }

        double y = function(coeffs, x, dim);
        sum += y;
    }
    // F = a/N* sum(f(Xi)), a = (x1 - x0)(y1 - y0)...
    double a = 1.0;
    for (int d = 0; d < dim; d++) {
        a *= (right[d] - left[d]);
    }
    double result = a * sum / (double)samples;
    return result;
}

void integrateCPUHighDimPart(const double *coeffs, int dim, double *left, double *right, double *result, const uint32_t &samples, const uint64_t &seed, pointFunction_t function){
    double sum = 0.0;
    double x[MAX_DIMENSION];

    thread_local std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (uint32_t i = 0; i < samples; i++) {
        for (int d = 0; d < dim; d++) {
            x[d] = dist(rng) * (right[d] - left[d]) + left[d];
        }

        double y = function(coeffs, x, dim);
        sum += y;
    }
    double a = 1.0;
    for (int d = 0; d < dim; d++) {
        a *= (right[d] - left[d]);
    }
    *result = a * sum / (double)samples;
}




IntegrationResult integreateSequentialHighDim(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, pointFunction_t function) {
    ASSERT_DIMENSIONS(dim);
    srand(time(NULL));
    
    IntegrationResult result{};
    double integralValue;
    
    auto start = std::chrono::high_resolution_clock::now();
    integralValue = integrateCPUHighDim(coeffs, dim, left, right, time(NULL), totalSamples, function);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> computationTime = end - start;

    result.integralValue = integralValue;
    result.errorEstimate = 0.0; // Placeholder for error estimate
    result.computationTime = computationTime;
    // result.samplesUsed = totalSamples;
    return result;
}
IntegrationResult integrateParallelHighDim(const double *coeffs, int dim, double *left, double *right, const uint32_t &totalSamples, pointFunction_t function) {
    ASSERT_DIMENSIONS(dim);
    srand(time(NULL));

    const int numThreads = 32;
    const uint32_t samplesPerThread = (totalSamples + numThreads - 1) / numThreads;
    double results[numThreads];

    std::thread threads[numThreads];

    auto start = std::chrono::high_resolution_clock::now();
    int seed = time(NULL);
    for (int i = 0; i < numThreads; i++) {
        threads[i] = std::thread(integrateCPUHighDimPart, coeffs, dim, left, right, &results[i], samplesPerThread, seed, function);
    }

    for (int i = 0; i < numThreads; i++) {
        threads[i].join();
    }

    double integralValue = 0.0;
    for (int i = 0; i < numThreads; i++) {
        integralValue += results[i];
    }
    integralValue /= numThreads;
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> computationTime = end - start;

    IntegrationResult result{};
    result.integralValue = integralValue;
    result.errorEstimate = 1.0 / sqrt(totalSamples);
    result.computationTime = computationTime;
    // result.samplesUsed = totalSamples;
    return result;
}

IntegrationResult integrateCPUHighDim(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode, pointFunction_t function) {
    if (mode == SEQUENTIAL) {
        return integreateSequentialHighDim(coeffs, dim, left, right, totalSamples, function);
    } else {
        return integrateParallelHighDim(coeffs, dim, left, right, totalSamples, function);
    }
}

IntegrationResult integrateCPUHighDimLinear(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode) {
    return integrateCPUHighDim(coeffs, dim, left, right, totalSamples, mode, CPUFunctions::linearFunction);
}

IntegrationResult integrateCPUHighDimExpMinusSum(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode) {
    return integrateCPUHighDim(coeffs, dim, left, right, totalSamples, mode, CPUFunctions::expToThePowerOfMinusSum);
}
IntegrationResult integrateCPUHighDimMultiplicationInSine(const double *coeffs, int dim, double *left, double *right, uint32_t totalSamples, CPUCalculationMode mode) {
    return integrateCPUHighDim(coeffs, dim, left, right, totalSamples, mode, CPUFunctions::multiplicationInSine);
}
