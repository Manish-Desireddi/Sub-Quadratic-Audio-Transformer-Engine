# Contributing

## Build locally

### Prerequisites
- **CMake** `>= 3.24`
- A C++20 compiler: MSVC on Windows, GCC or Clang on Linux
- **Python 3.10+**
- Optional: the CUDA Toolkit (NVIDIA) or ROCm (AMD). Without one the build uses the CPU path.

### Environment
```bash
git clone https://github.com/Manish-Desireddi/Sub-Quadratic-Audio-Transformer-Engine.git
cd Sub-Quadratic-Audio-Transformer-Engine
python -m venv venv
venv\Scripts\activate        # Windows; use `source venv/bin/activate` elsewhere
pip install scikit-build-core pybind11
pip install -e ".[test]"
```

On a machine with a CUDA toolkit but no GPU (containers, CI), pass the target architectures instead of the default `native`:
```bash
pip install -e ".[test]" -C cmake.define.SUBQ_CUDA_ARCHITECTURES="75;86"
```

## Tests

C++ (Catch2, built with the project):
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Python:
```bash
python -m pytest tests/ --ignore=tests/test_quadratic.py
```

- `tests/e2e` drives the compiled `subq_cli`; those tests skip when the binary is not in `build/`, `build/Release/` or on `PATH`.
- `tests/test_benchmarks.py` and `tests/test_equivalence.py` need `python tests/download_audio.py` first (a public speech sample, fetched over the network).
- `tests/test_quadratic.py` is a demonstration that exhausts memory on purpose and is excluded from CI.

Sanitizers and fuzzers (Clang):
```bash
cmake -B build-san -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DFORCE_CPU=ON -DSUBQ_ENABLE_SANITIZERS=ON -DSUBQ_BUILD_FUZZERS=ON
cmake --build build-san && ctest --test-dir build-san --output-on-failure
```

Scripts under `python/` (`benchmark.py`, `inference.py`), `benchmarks/` and `notebooks/` are examples and are not run by CI.

## Pull requests

`master` is protected: nobody pushes to it directly except by merging a reviewed pull request.

1. Branch from `master` and keep the change to one topic.
2. Open a pull request and fill in the template. A behaviour change links a test that failed before it; a performance or quality claim gives the command, hardware and raw numbers.
3. CI must be green. The maintainer reviews and merges; contributors do not merge their own pull requests.
4. Research results (experiments, ablations, benchmarks) go in `benchmarks/results/` with the script that produced them, and are described in `docs/research/README.md` against the claim they support or falsify.

## Change rules

- A behaviour change comes with a test that failed before it.
- Anything that changes a documented number, claim or default updates the README and, if it is a design decision, an ADR in `docs/adr/`. `tests/test_docs_consistency.py` guards the mechanical parts.
- Keep the release version identical in `pyproject.toml`, `python/subq_audio/__init__.py`, `CHANGELOG.md` and `src/main.cpp`; `tests/test_version_consistency.py` checks it.
- There is no formatter configuration in the repository and CI does not enforce style. Match the surrounding code.

## Architecture context

Read [Architecture.md](Architecture.md) and the ADRs in [docs/adr](docs/adr/README.md) before changing the kernels, the memory arena or the wire protocol.
