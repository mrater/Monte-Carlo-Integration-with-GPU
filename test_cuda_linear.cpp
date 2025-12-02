#include "cuda_integration.h"
#include <iostream>

int main(){
    int dim;
    std::cerr << "Enter dimension: ";
    std::cin >> dim;

    double* coeffs = new double[dim + 1];
    double* left = new double[1];
    double* right = new double[1];

    uint32_t samples;

    std::cerr << "Enter coefficients (last is bias): ";
    
    for(int i = 0; i <= dim; i++){
        std::cin >> coeffs[i];
    }

    std::cerr << "Enter left bound:";
    std::cin >> left[0];
    std::cerr << "Enter right bound:";
    std::cin >> right[0];

    std::cerr << "Enter number of samples: ";
    std::cin >> samples;
    
    IntegrationResult result = integrateLinearCUDA(coeffs, dim, left, right, samples);

    double timeMs = result.computationTime.count() * 1000.0;
    std::cerr << "Val, Error, Time\n";
    std::cout << result.integralValue << ", " << result.errorEstimate << ", " << timeMs << "\n";

}