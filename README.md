# Bike Rental Demand Forecasting

**[Open the live dashboard](https://mloqiii.github.io/bike-demand-forecasting/)**

How many bikes will be rented on a given day? Useful for planning fleet and staff.

## Results (last 120 days, unseen by the models)

| Model | Mean absolute error |
|---|---:|
| Same day last week (baseline) | 1,342 |
| Random forest | 1,010 |
| **Gradient boosting** | **912** |

## Method
- Time-ordered train and test split, so the model never trains on the future
- Lag features use only values from two or more days earlier
- Weather for the target day is assumed to be available from a forecast. Observed weather is used here, so real errors would be somewhat higher.

## Run it
```bash
pip install -r requirements.txt
python analysis.py   # writes site/index.html
python -m pytest
```

Data: Capital Bikeshare daily rentals, via the Interpretable Machine Learning book.

**Muhammad Luqman** · [LinkedIn](https://linkedin.com/in/luqman-rose)
