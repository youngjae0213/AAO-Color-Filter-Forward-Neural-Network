# AAO Color Filter · Forward Neural Network

Predict the visible transmittance spectrum of a nanoporous Fabry–Perot color filter from its geometry. The forward neural network (FNN) learns from electromagnetic simulations so it can evaluate proposed designs quickly. It is the forward stage of MIDAS, the study’s inverse-design and surrogate-validation framework.

[Quick start](#quick-start) · [Training](#train-on-your-fdtd-data) · [Companion inverse design](https://github.com/youngjae0213/AAO-Color-Filter-Inverse-Neural-Network) · [Paper](https://doi.org/10.1021/acsaom.6c00260)

![Nanoporous Ag/AAO/Ag filter cross-section beside an illustrative synthetic transmittance spectrum](assets/forward-surrogate.png)

## From filter geometry to spectrum

The filter is an Ag / anodic aluminum oxide (AAO) / Ag stack on glass. Light resonates in the porous AAO cavity between the silver layers. Changing the pore radius or period changes the porosity and effective refractive index of the cavity. Changing the AAO thickness changes the optical path through it. Together these parameters shape the wavelengths the filter transmits.

The study generated **22,491 geometry–spectrum pairs** with finite-difference time-domain (FDTD) simulations. The sweep used 2 nm steps for the three varying dimensions and excluded overlapping pores where the pore diameter exceeded the period. The transmittance spectrum contains **301 values**, one per nanometer from **400 to 700 nm**. See §4.1 of the [paper](https://doi.org/10.1021/acsaom.6c00260).

| Geometry input | Column | Study range |
| --- | --- | --- |
| Pore radius | `r_nm` | 10–50 nm |
| Pore period | `p_nm` | 20–100 nm |
| Top silver thickness | `topAg_nm` | Fixed at 20 nm |
| AAO cavity thickness | `AAO_nm` | 150–250 nm |
| Bottom silver thickness | `botAg_nm` | Fixed at 20 nm |

## How the FNN is trained and used

1. **Prepare the data.** The script shuffles the paired rows into roughly 70% training, 15% validation and 15% test sets. It learns the geometry and spectrum standardization parameters from the training rows and applies the same transformations to validation and test rows.
2. **Fit the surrogate.** A multilayer perceptron maps the five standardized geometry inputs to 301 standardized transmittance values. Adam minimizes mean squared error against the simulated spectra. Training and validation curves report RMSE in standardized space.
3. **Evaluate on held-out geometries.** The script reverses target standardization before comparing each predicted spectrum with its FDTD reference. The reported test RMSE is in transmittance-fraction units. Spectrum overlays show where curves disagree, and the scatter plot summarizes agreement across wavelengths.
4. **Screen inverse-design candidates.** The companion mixture density network (MDN) proposes geometries for a target spectrum. The trained FNN predicts each candidate’s spectrum. The validation code converts the target and predicted spectra to CIE L\*a\*b\* and computes **ΔE<sub>2000</sub>** (CIEDE2000). Selected candidates can then be checked with FDTD. [Spectrum-to-color calculation](https://github.com/youngjae0213/AAO-Color-Filter-Inverse-Neural-Network#how-the-color-difference-is-calculated)

Spectral RMSE and ΔE<sub>2000</sub> answer different questions. Spectral RMSE measures differences across sampled wavelengths. ΔE<sub>2000</sub> measures the perceptual color difference after the spectra have been converted under a specified illuminant and observer. The FNN is trained on spectra, which lets the same predictions be evaluated under a different color calculation. Its study settings cover the simulated geometry range and fixed silver thicknesses shown above.

## Quick start

Use Python 3.11 in a virtual environment. The [synthetic example](dataset_example.csv) uses 18 fictional geometries and analytically generated spectra. It shows the data format and exercises training, prediction and reporting on CPU.

```bash
python -m pip install -r requirements.txt
python AAO_FNN.py train --data dataset_example.csv --epochs 2 --device cpu --output-dir outputs/demo
python AAO_FNN.py predict --data dataset_example.csv --checkpoint outputs/demo/fnn_spectrum.pt --output outputs/demo/predictions.csv
```

## Train on your FDTD data

Use a CSV or the first worksheet of an XLSX workbook. For spectral training, include all five geometry columns and `T_400` through `T_700` as transmittance fractions. The script selects the columns by name and orders wavelengths from 400 to 700 nm. For prediction, a table containing only the geometry columns is sufficient.

```bash
python AAO_FNN.py train --profile midas --data data/spectra.csv --output-dir outputs/midas
```

| Profile | Hidden layers | Activation | Batch size | Learning rate | Epochs |
| --- | --- | --- | ---: | ---: | ---: |
| `baseline` (default) | 64, 128, 128, 128 | ReLU | 16 | 0.001 | 2,000 |
| `midas` | 512, 512, 256, 512, 512, 256 | LeakyReLU | 32 | 0.0003613 | 1,700 |

The `midas` profile follows the FNN architecture and training settings in §4.2 of the paper. The repository makes its own seeded split. Benchmark comparisons require the original research data and split. To align the held-out split across these two repositories, train on the same input rows in the same order and use the same `--seed`. [Paper and data availability](https://doi.org/10.1021/acsaom.6c00260)

## Read the outputs

| File | Use |
| --- | --- |
| `fnn_spectrum.pt` | Load the model, geometry column order, wavelength grid and scaler parameters for inference or MDN validation |
| `1_rmse_vs_epoch.xlsx`, `rmse_curve.png` | Compare training and validation error over time |
| `2_spectrum_prediction_results.xlsx` | Compare reference and predicted spectra for held-out geometries on paired sheets |
| `predicted_vs_actual.png`, `scatter_all.png` | Inspect spectrum overlays and wavelength-level agreement |
| `3_scatter_actual_vs_predicted.xlsx` | Inspect paired simulated and predicted transmittance values. Large tables export as CSV. |

## Direct Lab prediction

The earlier color-only workflow learns geometry → Lab directly. Train with `--target lab` and columns `L`, `a` and `b` alongside the geometry. It produces `fnn_lab.pt` and `lab_predictions.csv`. Trusted legacy `FNN_T.pth` and `FNN_Lab.pth` checkpoints can be loaded with `predict --trust-legacy-checkpoint`.

## Reuse and research data

The demonstration data and the example spectra in the workflow figure are synthetic. For code or figure reuse inquiries, contact the repository owner. For the study results and research data requests, see the article and its data availability statement. [Article and Supporting Information](https://doi.org/10.1021/acsaom.6c00260)

## Citation

H. J. Cho, Y. Lee, K. W. Jeong, D. Lee, and Y. S. Do. “Probabilistic Inverse Design of Nanoporous Fabry–Perot Color Filters via Mixture Density Networks.” *ACS Applied Optical Materials* 4 (7), 2155–2164 (2026). H. J. Cho and Y. Lee contributed equally. [DOI 10.1021/acsaom.6c00260](https://doi.org/10.1021/acsaom.6c00260).
