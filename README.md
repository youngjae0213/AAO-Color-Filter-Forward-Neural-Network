# AAO Color Filter · Forward Neural Network

A PyTorch surrogate predicts the 400–700 nm transmittance spectrum of a nanoporous Ag/AAO/Ag Fabry–Perot color filter from its geometry. In **MIDAS**, the surrogate screens structures proposed by a mixture density network (MDN) before selected designs are re-simulated with FDTD. [Inverse design with the MDN](https://github.com/youngjae0213/AAO-Color-Filter-Inverse-Neural-Network) · [Paper](https://doi.org/10.1021/acsaom.6c00260)

![Cross-section of a nanoporous AAO filter beside a transmittance spectrum from the example FDTD workbook](assets/forward-surrogate.png)

## How the FNN fits the study

The study simulated **22,491** geometries with finite-difference time-domain (FDTD) simulations. It varied pore radius, pore period and AAO thickness while holding both Ag layers at **20 nm**. The FNN learns the geometry-to-spectrum mapping from those simulations. For inverse design, the MDN proposes geometries and the FNN predicts their spectra. The companion repository converts target and predicted spectra to CIE Lab and computes CIEDE2000. Selected designs are checked with FDTD.

The 2025 KNU-EE Research Congress poster explored forward prediction using transfer-matrix spectra. The FDTD-based surrogate described here was used in the later journal study.

## Run the example

Use Python 3.11 in a virtual environment. The five-row workbook exercises training, prediction and report generation on CPU.

```bash
python -m pip install -r requirements.txt
python AAO_FNN.py train --data dataset_example.xlsx --epochs 2 --device cpu --output-dir outputs/demo
python AAO_FNN.py predict --data dataset_example.xlsx --checkpoint outputs/demo/fnn_spectrum.pt --output outputs/demo/predictions.csv
```

## Train on your FDTD data

Use a CSV or the first worksheet of an XLSX workbook. The script reads columns by name and orders the 301 wavelength columns numerically.

| Role | Required columns |
| --- | --- |
| Geometry, in nm | `r_nm` (pore radius), `p_nm` (pore period), `topAg_nm` (top Ag), `AAO_nm` (AAO layer), `botAg_nm` (bottom Ag) |
| Spectrum target, transmittance fraction | `T_400` through `T_700`, inclusive, at 1 nm intervals |
| Lab target, when using `--target lab` | `L`, `a`, `b` |

Training expects geometry and the selected target. Prediction expects geometry only.

```bash
python AAO_FNN.py train --profile midas --data data/spectra.csv --output-dir outputs/midas
```

The `midas` profile uses the paper's FNN widths (512, 512, 256, 512, 512, 256, 301), LeakyReLU, Adam, a learning rate of 3.613 × 10⁻⁴, batches of 32 and 1,700 epochs. This implementation uses a seeded, approximately 70/15/15 split and fits both standard scalers on the training rows. The MLP minimizes mean squared error in standardized units. Training and validation plots report standardized RMSE. Held-out RMSE uses the original target units.

The default `baseline` profile uses the architecture of the original public script. For a direct Lab surrogate used in the earlier color-only workflow, run `python AAO_FNN.py train --target lab --data data/lab.xlsx --output-dir outputs/lab`. New checkpoints include the architecture and preprocessing. Legacy `FNN_T.pth` and `FNN_Lab.pth` with serialized scikit-learn scalers can be used with `predict --trust-legacy-checkpoint` when the file source is trusted.

The example workbook is a small execution check. The article explains how to request the full research data. Comparing against the published benchmark requires the original experiment setup and split. [Publication and Supporting Information](https://doi.org/10.1021/acsaom.6c00260)

## Outputs

| Output | What it contains |
| --- | --- |
| `fnn_spectrum.pt` or `fnn_lab.pt` | Trained surrogate, input and target schema, and scaler parameters |
| `1_rmse_vs_epoch.xlsx`, `rmse_curve.png` | Training and validation RMSE |
| `2_spectrum_prediction_results.xlsx` | Held-out FDTD and predicted spectra on separate sheets |
| `3_scatter_actual_vs_predicted.xlsx`, `scatter_all.png` | Paired transmittance values and comparison plot. Large point tables use CSV. |
| `predicted_vs_actual.png` | Up to three held-out spectrum overlays |
| `lab_predictions.csv` | Actual and predicted coordinates in Lab mode |

Example plots from the original public FNN run show three views of the model output. [Spectrum overlays](results/predicted_vs_actual.png) · [Loss curve](results/MSE_curve.png) · [Transmittance scatter](results/scatter_all.png)

## Citation

H. J. Cho, Y. Lee, K. W. Jeong, D. Lee, and Y. S. Do. “Probabilistic Inverse Design of Nanoporous Fabry–Perot Color Filters via Mixture Density Networks.” *ACS Applied Optical Materials* 4 (7), 2155–2164 (2026). H. J. Cho and Y. Lee contributed equally. [DOI 10.1021/acsaom.6c00260](https://doi.org/10.1021/acsaom.6c00260).
