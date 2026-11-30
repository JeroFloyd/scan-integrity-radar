# This default matches the RTX 4050 used for development. Override it for
# another GPU, for example with make CUDA_ARCH=sm_75.
NVCC ?= nvcc
CUDA_ARCH ?= sm_89
NVCCFLAGS ?= -O2 -std=c++17
TARGET = bin/scan_integrity
SOURCE = src/scan_integrity.cu

all: $(TARGET)

$(TARGET): $(SOURCE)
	mkdir -p bin
	$(NVCC) -arch=$(CUDA_ARCH) $(NVCCFLAGS) -Xcompiler=-Wall,-Wextra $(SOURCE) -o $(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all clean
