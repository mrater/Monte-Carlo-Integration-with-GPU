#pragma once
#include <cuda_runtime.h>
class GPUFunctions{
    public:
        // f(x) = a * x + b
        __device__ static double linearFunction(double a, double b, double x);
        
        // f(x0, x1, ..., x_n) = c0*x0 + c1*x1 + ... + cn*xn (last coefficient is bias)
        __device__ static double linearFunctionHighDimension(const double coeffs[], const double x[], const int &n);
        __device__ static double expToThePowerOfMinusSum(const double coeffs[], const double x[], const int &n);
        __device__ static double multiplicationInSine(const double coeffs[], const double x[], const int &n);

        enum PointFunctionType {
            LINEAR_HIGH_DIMENSION,
            EXP_MINUS_SUM,
            MULTIPLICATION_IN_SINE
        };
};