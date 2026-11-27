# Environment notes

The historical server environment recorded in the archive was:

- Linux + WSL2
- Python 3.12.14
- PyTorch 2.13.0+cu129
- Triton 3.7.1
- vLLM 0.28.0
- CUDA toolkit 12.6 for the standalone LM Head probe; runtime CUDA 12.9
- RTX 3090, sm_86, one visible GPU per measured process

These are observations, not a lock file. The portable CPU audit only needs
Python 3.11+ and its standard library. The GPU path additionally needs a
compatible PyTorch/Triton/vLLM installation, a local Qwen3-VL checkpoint, and
for CUTLASS targets, a pinned CUTLASS include directory.

`gpu.observed.txt` deliberately contains comments rather than an installable
pin: the exact private wheel set and vLLM patch were not recovered. Do not
assume a fresh pip install reproduces the historical numbers.
