# Reproduction code: Whittington & Bogacz (2017), predictive coding vs backprop

| File | What it is |
|---|---|
| `pc_core.py` | The implementation (network, BP, PC inference and learning, data loading, training loop). Both notebooks import it, so **keep it in the same folder as the notebooks**. |
| `01_replication_WB2017.ipynb` | Replicates the paper's Fig. 5 (toy network) and Fig. 6 (MNIST), plus correctness checks. |
| `02_beyond_the_paper.ipynb` | Two extra experiments: (A) depth and inference budget, (B) noisy error neurons. |
| `followup_experiments.py` | Script for the follow-up experiments (E1–E3) shown in notebook 01. Run `python followup_experiments.py` from this folder; results go to `results_replication/followup/` (existing results are never overwritten). |
| `requirements.txt` | Python packages (pinned to the versions this was tested with). |

## 1. Create the environment (conda)

First go to this folder (pip and Jupyter look for files relative to where the terminal is; run `pwd` and `ls` to check that you can see `requirements.txt`):

```bash
cd /Users/mk/Documents/UM6P/AdvancedAI/Reproduction_Code
conda create -n pc-wb2017 python=3.11 -y
conda activate pc-wb2017
pip install -r requirements.txt
```

Register the environment as a Jupyter kernel (so the notebooks can select it):

```bash
python -m ipykernel install --user --name pc-wb2017 --display-name "Python (pc-wb2017)"
```

Check the install:

```bash
python -c "import torch, torchvision, sklearn, pandas, matplotlib; print('torch', torch.__version__)"
```

To remove it later: `conda deactivate && conda env remove -n pc-wb2017`.

## 2. Run the notebooks

```bash
conda activate pc-wb2017
jupyter lab            # opens in the browser; open a notebook from this folder
```

In JupyterLab, choose the kernel **Python (pc-wb2017)** (top right of the notebook).
In VS Code, open the notebook, click *Select Kernel*, and pick the same environment.

**Always start Jupyter from this folder** (or make sure the notebook's working directory is this
folder): `import pc_core` and the `data/` and `results_*/` folders are all relative to it.

### Quick test first (about 2 minutes)

Each notebook has a smoke-test mode that uses the small offline 8x8 digits dataset and tiny
networks. It checks that everything runs. **Its numbers are not comparable to the paper.**
Set the environment variable **before** starting Jupyter:

```bash
PC_QUICK_TEST=1 jupyter lab          # macOS / Linux
```

```powershell
$env:PC_QUICK_TEST="1"; jupyter lab  # Windows PowerShell
```

Quick-test results go to `results_replication_quick/` and `results_beyond_quick/`, separate from the full run.

### Full run

Start Jupyter normally (without `PC_QUICK_TEST`) and run the cells from top to bottom.

* **MNIST is downloaded automatically** on first use into `./data/` (about 12 MB, internet needed once).
* Results are saved as JSON/CSV in `results_replication/` and `results_beyond/`. **Re-running a notebook reloads
  finished runs instead of recomputing them. Delete a file (or the folder) to recompute.** If you change a
  setting in a notebook (epochs, seeds, `beta`, ...), delete the old results first, otherwise the cached
  runs from the old setting are reused.
* Time on a laptop CPU: one PC epoch on MNIST took about 25 s and one BP epoch about 6 s (Apple silicon, measured
  on a short run; the notebooks quote more cautious estimates). A CUDA GPU is used automatically if available.

## 3. Notes

* Tested with Python 3.11, macOS (arm64), CPU only. Apple's `mps` GPU backend is not used (the code picks `cuda` or `cpu`).
* Everything runs in float32.
* The dataset split is ours: validation = last 10,000 images of a seeded shuffle of the 60,000 training images
  (the paper does not define it); the official 10,000 test images are kept separate.
