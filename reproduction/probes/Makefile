NVCC ?= nvcc
ARCH ?= sm_80
BIN := bin

all: $(BIN)/launch_count $(BIN)/fault

$(BIN)/%: workloads/%.cu
	mkdir -p $(BIN)
	$(NVCC) -O2 -arch=$(ARCH) -o $@ $<

clean:
	rm -rf $(BIN)
