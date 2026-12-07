# Mini TPU: common tasks.  `make help` lists them.
SIZES ?= 4 8 16 32
UV    ?= uv run -q

.PHONY: help build all-sizes test test-gemm test-gpt demo perf docs-data clean

help:
	@echo "make build       build the 16x16 TPU simulator (build/N16)"
	@echo "make all-sizes   build 4x4, 8x8, 16x16 and 32x32"
	@echo "make test        bit-exact tests: random GEMMs on every size + GPT on TPU vs golden"
	@echo "make demo        live Shakespeare generation on the simulated TPU"
	@echo "make perf        array-size study, roofline profile, Mac baseline (needs torch)"
	@echo "make docs-data   regenerate docs/data.js from the measurement files"
	@echo "make clean       remove build/"

build:
	./build.sh 16

all-sizes:
	@for n in $(SIZES); do ./build.sh $$n || exit 1; done

test: all-sizes test-gemm test-gpt

test-gemm:
	@for n in $(SIZES); do $(UV) tests/test_gemm.py $$n 300 || exit 1; done

test-gpt:
	$(UV) tests/test_gpt.py 300

demo: build
	$(UV) demo.py

perf: all-sizes
	$(UV) perf/compare.py
	$(UV) perf/tpu_profile.py
	$(UV) perf/mac_baseline.py
	$(UV) models/eval_quant.py
	python3 perf/export_docs.py

docs-data:
	python3 perf/export_docs.py

clean:
	rm -rf build
