SRCS := cuda_integration.cu cpu_integration.cpp
HEADERS := gpu_functions.h cuda_integration.h 
NVCCFLAGS := -g
CXXFLAGS := -O3
TARGETS := test_linear test_exp test_sin

all: $(TARGETS)

test: %: $(SRCS) $(HEADERS)
	nvcc $@.cpp $(NVCCFLAGS) -o $@ $(SRCS) $(CXXFLAGS)

test_linear: %: $(SRCS) $(HEADERS)
	nvcc $@.cpp $(NVCCFLAGS) -o $@ $(SRCS) $(CXXFLAGS)

test_sin: %: $(SRCS) $(HEADERS)
	nvcc $@.cpp $(NVCCFLAGS) -o $@ $(SRCS) $(CXXFLAGS)

test_exp: %: $(SRCS) $(HEADERS)
	nvcc $@.cpp $(NVCCFLAGS) -o $@ $(SRCS) $(CXXFLAGS)

clean:
	rm -f $(TARGETS)

.PHONY: all clean $(TARGETS)