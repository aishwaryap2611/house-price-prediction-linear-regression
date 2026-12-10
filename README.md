# House Price Prediction using Linear Regression

A beginner-friendly machine learning project that predicts median house values on the **California Housing** dataset using **Linear Regression**. It covers the full ML workflow: data loading, EDA, preprocessing, training, evaluation, model saving and reporting.

## Project Structure

```
.
├── task1_ml_linear_regression.ipynb        # Notebook with code, plots and comments
├── Final_House_Price_Prediction_Report.pdf # Short project report
├── house_price_model.pkl                   # Saved trained model
├── predict.py                              # Predict a price from new inputs
├── requirements.txt                        # Python dependencies
├── figures/                                # Plots saved by the notebook
└── README.md
```

## Dataset

- Source: `sklearn.datasets.fetch_california_housing` (1990 US census data)
- 20,640 rows, 8 features and 1 target
- Features: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- Target: `MedHouseVal` (median house value in units of $100,000)

## Workflow

1. Load the dataset into a pandas DataFrame
2. EDA: missing values, duplicates, distributions, outliers, correlations
3. Split the data 80% train / 20% test (`random_state=42`)
4. Train a `LinearRegression` model
5. Evaluate with MAE, MSE, RMSE and R²
6. Plot actual vs predicted values and residuals
7. Save the model with pickle and test it by reloading
8. Optional: compare Ridge and Random Forest with cross-validation

## Results (test set)

| Metric | Value |
|--------|-------|
| MAE    | 0.5332 (about $53,000) |
| MSE    | 0.5559 |
| RMSE   | 0.7456 |
| R²     | 0.5758 |

## Key Findings

- House prices are right-skewed and **capped at $500,000**, which causes a spike at 5.0.
- `MedInc` has the strongest correlation with price (0.69).
- `AveRooms` and `AveBedrms` are highly correlated (0.85), and so are `Latitude` and `Longitude` (-0.92).
- `AveRooms`, `AveBedrms`, `AveOccup` and `Population` contain extreme outliers.
- The model explains about 58% of the variation in prices. Residuals show that the price cap and outliers limit a linear model.

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/aishwaryap2611/house-price-prediction-linear-regression.git
cd house-price-prediction-linear-regression

# 2. (Optional) create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open the notebook
jupyter notebook task1_ml_linear_regression.ipynb
```

### Predict on new inputs

After running the notebook (or using the included `house_price_model.pkl`):

```bash
python predict.py
```

Enter the eight feature values when prompted and the script prints the predicted house value.

## Possible Improvements

- Feature engineering (bedrooms per room, rooms per person, log transforms)
- Outlier handling and dealing with the capped prices
- Ridge / Lasso regularisation on scaled features
- Non-linear models such as Random Forest or Gradient Boosting
- Cross-validation and hyper-parameter tuning

## Tools Used

Python, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, pickle

## Author

**Aishwarya Amol Patil**
