# Processor Cold Plate: Joint State and Parameter Estimation with an EKF

Course project for **CHE 620 – Advanced Applied Mathematics**, Department of Chemical Engineering, University of Waterloo.

![EKF vs open loop](plots/comparison.gif)

## Overview

A 2D laminar coolant channel heated from below by a processor is modelled with finite differences
(upwind advection, central diffusion, implicit Euler). An **Extended Kalman Filter** uses three noisy
wall-temperature sensors to estimate both the full temperature field and the coolant's thermal
diffusivity (θ = 1/Pe). The filter starts from a nominal value that is 15% off.
An open-loop simulation that uses the nominal diffusivity is the baseline.

**Result:** the EKF recovers α/α_nom = 0.853 ± 0.009 (true 0.850) and lowers the field RMSE from ~0.27 K (open loop) to ~0.01 K.

## Files

| File | Contents |
|---|---|
| `model.py` | Forward model: grid, matrix assembly, time stepping |
| `ekf.py` | EKF on the augmented state `[T; θ]` |
| `utils.py` | Plots, comparison GIF, error metrics |
| `CMP_EKF.ipynb` | Runs the simulation and generates the figures in `plots/` |

## Usage

```bash
pip install -r requirements.txt
jupyter notebook CMP_EKF.ipynb
```

Running the notebook writes per-step snapshots to `frames/` (not tracked) and saves the figures to `plots/`.
