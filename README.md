# Polymer Identification from FTIR Spectra using SVM

Classifies 6 recyclable plastic types (**PET, HDPE, LDPE, PP, PVC, PS**) from 16 FTIR spectral bands using Support Vector Machines.

## Dataset
- `FtirC4_reduced_16bands.csv`: 3000 samples, 16 transmittance bands (399–4000 cm⁻¹) + polymer label
- 352 duplicates removed → 2648 samples (PS and PVC lost the most rows, so a stratified split is used)

## Approach
1. Data cleaning (missing values, duplicates)
2. EDA: class distribution, band correlation heatmap, per-class box plots
3. Label encoding + standardisation (scaler fit on training data only)
4. Stratified 80/20 train/test split
5. Compare SVM kernels (linear, poly, sigmoid, rbf) with accuracy, AUC and 5-fold CV
6. Evaluate best model: confusion matrix, per-class report, learning curve

## Results

| Kernel | Test accuracy | 5-fold CV | AUC |
|--------|---------------|-----------|-----|
| **rbf** | **0.970** | 0.958 | 0.999 |
| linear | 0.960 | 0.959 | 0.997 |
| poly | 0.900 | 0.887 | 0.997 |
| sigmoid | 0.500 | 0.522 | 0.827 |

- LDPE, PET, HDPE and PP are identified with F1 ≥ 0.98.
- The main confusion is **PS vs PVC** (PS recall 0.83).

## Limitations
- Clean lab-style spectra only; noisy or mixed plastics are untested.
- `C` and `gamma` were left at defaults (no hyperparameter tuning yet).

## Run it
```bash
pip install -r requirements.txt
jupyter notebook svm_polymer_detection.ipynb
```
Keep the CSV in the same folder as the notebook.

## Next steps
GridSearchCV tuning, PCA, and comparison with Random Forest / XGBoost.
