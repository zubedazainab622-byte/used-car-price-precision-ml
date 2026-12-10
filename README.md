# Used Car Price Precision — ML Pipeline

Machine Learning training, evaluation, conformal uncertainty calibration, and inference package for **Used Car Price Precision**, trained on the CarDekho Used Car Dataset (`ml/dataset/car_details_v3.csv`).

## Model Evaluation Summary (6,917 Cleaned Records · 80/20 Stratified Split)

| Algorithm | Test R² | 5-Fold CV R² | MAE (₹) | RMSE (₹) |
|---|---:|---:|---:|---:|
| **XGBoost Regressor** *(Selected)* | **0.9037** | 0.8861 | **₹74,759** | **₹155,804** |
| Gradient Boosting Regressor | 0.8930 | 0.9060 | ₹76,740 | ₹164,172 |
| Random Forest Regressor | 0.8648 | 0.8961 | ₹80,234 | ₹184,557 |
| Linear Regression | 0.8393 | 0.8674 | ₹91,999 | ₹201,216 |
| Decision Tree Regressor | 0.8222 | 0.8348 | ₹99,154 | ₹211,634 |

## Usage

```bash
pip install -r requirements.txt
python ml/train.py
```

Or install as a package (used by `used-car-price-precision-backend`):

```bash
pip install .
```
