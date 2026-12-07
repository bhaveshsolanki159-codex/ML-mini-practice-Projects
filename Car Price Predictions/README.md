# Used Car Price Prediction (Quikr)

An end-to-end machine learning regression project that cleans real-world used car listings from Quikr, performs exploratory data analysis, applies domain-driven **feature engineering**, and predicts resale prices using a Scikit-Learn `LinearRegression` pipeline.

---

## Project Structure

| File | Description |
|---|---|
| `quikr_car.csv` | Raw Quikr car listings dataset (`892` rows, `6` columns). |
| `Cleaned_Car_data.csv` | Cleaned dataset exported from the notebook (`816` rows). |
| `quikr.ipynb` | Main Jupyter notebook covering data cleaning, EDA, feature engineering, model training, evaluation, and model export. |
| `LinearRegressionModel.pkl` | Serialized Scikit-Learn `Pipeline` (`ColumnTransformer` + `OneHotEncoder` + `LinearRegression`). |
| `README.md` | Project documentation. |

---

## Dataset & Data Cleaning

Raw listings in `quikr_car.csv` (`892` rows) contain noisy, string-formatted fields. The cleaning pipeline in `quikr.ipynb` performs the following steps:

1. **Price:** Removed `'Ask For Price'` rows, stripped commas, converted to `int`, and filtered out the extreme outlier (`Price >= 60,00,000`).
2. **Year:** Filtered out non-numeric entries and converted to `int`.
3. **Kilometers Driven (`kms_driven`):** Extracted the numeric distance, stripped commas, removed `'Petrol'` entries, and converted to `int`.
4. **Fuel Type:** Dropped rows with missing `fuel_type` values.
5. **Car Name (`name` & `full_name`):** Preserved `full_name` for keyword/trim extraction and normalized `name` to its first 3 words.

This leaves **`815` clean rows** across `25` car brands (`Maruti`, `Hyundai`, `Mahindra`, `Tata`, `Honda`, `Audi`, `BMW`, `Mercedes`, etc.) and `3` fuel types (`Petrol`, `Diesel`, `LPG`).

---

## Feature Engineering

To help `LinearRegression` capture non-linear depreciation and brand-tier differences without switching to complex algorithms, `engineer_car_features()` creates:

| Feature | Description |
|---|---|
| `car_model` | First 2 words of the car name so rare 3-word variants share model-level signal. |
| `car_age` | Vehicle age (`2020 - year`). |
| `car_age_squared` | Squared age to model faster depreciation in earlier years. |
| `log_kms_driven` | `np.log1p(kms_driven)` to reduce skewness from extreme mileage outliers. |
| `is_luxury_brand` | Binary flag for luxury brands (`Audi`, `BMW`, `Mercedes`, `Jaguar`, `Land`, `Volvo`, `Mini`). |
| `luxury_age_interaction` | `is_luxury_brand * car_age` to allow a steeper depreciation slope for luxury cars. |
| `luxury_kms_interaction` | `is_luxury_brand * log_kms_driven` for luxury mileage sensitivity. |
| `is_suv` | Binary flag identifying SUVs/MPVs (e.g., `Scorpio`, `Fortuner`, `Innova`, `Endeavor`, `XUV500`, `Duster`, `Creta`). |
| `suv_age_interaction` | `is_suv * car_age` to capture SUV/MPV resale retention. |
| `has_all_wheel_drive` | Extracted from `full_name` (`4x4`, `4wd`, `awd`, `quattro`, `xdrive`, `sdrive`). |
| `is_automatic` | Extracted from `full_name` (`auto`, `amt`, `dsg`, `cvt`, `tiptronic`, `cabriolet`, `portfolio`). |
| `is_top_variant` | Extracted from `full_name` (`zxi`, `zdi`, `vxi`, `vdi`, `sx`, `titanium`, `sportz`, `asta`, `prestigio`, `premium`, `luxury`). |

---

## Model & Performance

The model uses a Scikit-Learn `Pipeline`:
- **Preprocessing:** `make_column_transformer` with `OneHotEncoder(handle_unknown='ignore')` on `['name', 'car_model', 'company', 'fuel_type']` and `remainder='passthrough'` for engineered numeric features.
- **Estimator:** `LinearRegression()`

### Evaluation Results
- **80/20 Train-Test Split (`random_state=42`):** `R² = 0.7516`
- **5-Fold Cross-Validation (`KFold(n_splits=5, shuffle=True, random_state=42)`):** `R² = 0.7619 (± 0.0994)`

---

## Getting Started

### Prerequisites
Install the required Python libraries:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn notebook
```

### Run the Notebook
Open and run `quikr.ipynb` in Jupyter or VS Code to reproduce the data cleaning, visualizations, model training, and `LinearRegressionModel.pkl` export.

### Predict Using `LinearRegressionModel.pkl`
Pass raw inputs through `engineer_car_features()` before calling `predict()`:

```python
import pickle
import numpy as np
import pandas as pd

def engineer_car_features(dataframe, name_column='full_name'):
    df = dataframe.copy()
    raw_name = df[name_column] if name_column in df.columns else df['name']
    raw_name_lower = raw_name.str.lower()

    df['name'] = raw_name.str.split().str.slice(0, 3).str.join(' ')
    df['car_model'] = raw_name.str.split().str.slice(0, 2).str.join(' ')
    df['car_age'] = 2020 - df['year']
    df['car_age_squared'] = df['car_age'] ** 2
    df['log_kms_driven'] = np.log1p(df['kms_driven'])

    luxury_brands = ['Audi', 'BMW', 'Mercedes', 'Jaguar', 'Land', 'Volvo', 'Mini']
    df['is_luxury_brand'] = df['company'].isin(luxury_brands).astype(int)
    df['luxury_age_interaction'] = df['is_luxury_brand'] * df['car_age']
    df['luxury_kms_interaction'] = df['is_luxury_brand'] * df['log_kms_driven']

    suv_pattern = (
        r'scorpio|fortuner|innova|endeavor|safari|xuv500|duster|ecosport|'
        r'creta|brezza|terrano|q3|q5|q7|x1|gla|freelander|yeti|bolero|'
        r'sumo|tavera|ertiga|lodgy|hexa'
    )
    df['is_suv'] = raw_name_lower.str.contains(suv_pattern).astype(int)
    df['suv_age_interaction'] = df['is_suv'] * df['car_age']

    df['has_all_wheel_drive'] = raw_name_lower.str.contains(
        r'4x4|4wd|awd|quattro|xdrive|sdrive'
    ).astype(int)
    df['is_automatic'] = raw_name_lower.str.contains(
        r'\bauto|\bamt\b|\bdsg\b|\bcvt\b|tiptronic|cabriolet|portfolio'
    ).astype(int)
    df['is_top_variant'] = raw_name_lower.str.contains(
        r'\bzxi\b|\bzdi\b|\bvxi\b|\bvdi\b|\bsx\b|titanium|sportz|asta|prestigio|premium|luxury'
    ).astype(int)

    return df

feature_columns = [
    'name', 'car_model', 'company', 'fuel_type',
    'car_age', 'car_age_squared', 'kms_driven', 'log_kms_driven',
    'is_luxury_brand', 'luxury_age_interaction', 'luxury_kms_interaction',
    'is_suv', 'suv_age_interaction',
    'has_all_wheel_drive', 'is_automatic', 'is_top_variant'
]

with open('LinearRegressionModel.pkl', 'rb') as file:
    model = pickle.load(file)

sample_car = pd.DataFrame(
    [['Maruti Suzuki Swift', 'Maruti', 2019, 100, 'Petrol']],
    columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
)
sample_features = engineer_car_features(sample_car, name_column='name')[feature_columns]
predicted_price = model.predict(sample_features)[0]
print(f"Predicted Price: ₹{predicted_price:,.2f}")
```

---

## Tech Stack
- **Python** (`pandas`, `numpy`)
- **Visualization** (`matplotlib`, `seaborn`)
- **Machine Learning** (`scikit-learn`)
- **Serialization** (`pickle`)
