# Running the five-lake notebook locally

Open [disproval-of-disproval.ipynb](disproval-of-disproval.ipynb) in VS Code and select **physiodecomp (Python 3.11)** using **Select Kernel → Python Environments**. Its interpreter is `C:\Users\auniy\anaconda3\envs\physiodecomp\python.exe`. A1 prints the interpreter path so environment mismatches are visible.

Run A1, A2, and B1 first. A1 verifies all 1,114 image paths, weather joins and split counts. B1 prepares 2,084 patches. B2 runs the current experiment (three seeds, both training arms, eight epochs). The experiment sizes and scoring are unchanged.

For the reference experiments, follow the prerequisites in sections D and E. Restart the kernel and rerun A1/A2 when switching between B and E because their patch variables overlap. Avoid Run All. Full D/E experiments have not been reproduced locally as part of initial setup.

## Environment

The project `.venv` initially inherits the existing Anaconda packages, with Rasterio installed locally. For a standalone environment on another machine, use Python 3.11 and run from the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r '.\d3motr1x\scripts\requirements-local.in'
```

The notebook automatically uses CUDA if PyTorch supports it, otherwise CPU. For this machine's RTX 3060, the matching GPU packages are `torch==2.11.0+cu128` and `torchvision==0.26.0+cu128`, obtained from the official PyTorch CUDA 12.8 index:

```powershell
& 'C:\Users\auniy\anaconda3\envs\physiodecomp\python.exe' -m pip install --force-reinstall --no-deps torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

This command targets the existing, dependency-equipped `physiodecomp` environment. The separate project `.venv` remains a CPU fallback; switching to it does not use the GPU installation above. For a new environment, follow the dependency installation first and use the [official PyTorch installer](https://pytorch.org/get-started/locally/) for a suitable CUDA build.

After changing PyTorch, **restart the notebook kernel**, then rerun A1 → A2 → B1 → B2. A1 should show `Device: cuda`, a PyTorch version ending in `+cu128`, and the RTX 3060 name. Already-loaded CPU modules will not change until the kernel restarts.

## Local paths

- Data: `D:\Algal Bloom\d3motr1x\Data\bloomwatch_full_data`
- Results: `d3motr1x/results/local_five_lakes/`
- Cache: `d3motr1x/.cache/five_lakes/`

Set `BLOOMWATCH_DATA_DIR`, `BLOOMWATCH_OUTPUT_DIR`, or `BLOOMWATCH_CACHE_DIR` before starting the kernel to override paths. `BLOOMWATCH_DEVICE` accepts `auto` (default), `cpu`, or `cuda`; explicit CUDA fails clearly if unavailable. A1 prints the resolved locations. Outputs persist locally; rerunning a section can replace its outputs. E2's patch cache alone uses about 2 GB, plus validation rasters.

Historical notebook outputs were cleared during migration so they are not confused with local results. The attached snapshots were not modified.
