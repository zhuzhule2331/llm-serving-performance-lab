# Historical TP2 W8 Overlay

This directory is a reference copy of the actual R7 overlay:

- `mlp_w8_pilot/__init__.py` — plugin hash
  `8efa2e59c52bc681456a730da27b732da4a35644ed6f6ba65a6390cfe6359727`;
- `mlp_w8_pilot/e5j_generated_kernels.py` — kernel hash
  `377bccad52bc6058cf8fbbc8e4f7bd256931f50e53705cedaedbaf31eedfdab8`;
- `sitecustomize.py` — narrow bootstrap that checks both hashes and exits with status
  78 on a mismatch.

The plugin imports two single-GPU modules via `E5L_ROOT`; see
[`../DEPENDENCIES.md`](../DEPENDENCIES.md). Those modules and their hashes are already
in the companion single-GPU project and are not rewritten here.

Do not put this directory on a global `PYTHONPATH`. The `sitecustomize.py` name is
special to Python and can terminate an unrelated interpreter if its required
environment variables or hashes are absent. It is intended only for the historical
serve process inside a disposable worktree.
