# AI-Based Prediction of Lithium-Ion Battery Cathode
# Performance Using Explainable Machine Learning

## Deep Neural Network (DNN) — Final V7 Model

### Overview

This project predicts the average lithium-ion battery
insertion voltage using a Deep Neural Network (DNN).

The model uses compositional, structural, electronic
and Magpie material descriptors. SHAP explainability
is used to interpret individual model predictions
and identify important material properties.

## Dataset

- Source: Materials Project
- Working ion: Lithium (Li)
- Total samples: 3354
- Unique electrodes: 2774
- Target variable: Average voltage (V)
- Training voltage domain: 0 <= V < 6
- Required input descriptors: 645
- Selected features: 250

## Model Architecture

Input Layer: 250 neurons
Hidden Layer 1: 60 neurons
Hidden Layer 2: 30 neurons
Output Layer: 1 neuron

- Activation: Swish
- Optimizer: AdamW
- Regularization: L2 and Dropout
- Loss: 0.7 MAE + 0.3 MSE
- Feature selection: Mutual Information
- Scaling: StandardScaler
- Missing value handling: Median imputation
- Total parameters: 16,921
- Random seed: 21

The model is a single DNN, not an ensemble.

## Final Model Performance

| Partition | Samples | R2 | MAE (V) | RMSE (V) |
|---|---:|---:|---:|---:|
| Training | 2457 | 0.8505 | 0.3053 | 0.4324 |
| Validation | 449 | 0.8024 | 0.3670 | 0.5169 |
| Domain Test | 332 | 0.7165 | 0.3991 | 0.5961 |
| Full Test | 345 | 0.5656 | 0.4863 | 0.9512 |

The domain test includes target voltages from 0 to
less than 6 V. The full test includes all test samples.

## Data Leakage Prevention

- Group-based dataset splitting.
- No electrode overlap between partitions.
- No endpoint material ID overlap between partitions.
- Training-only preprocessing and feature selection.
- Direct voltage, energy and capacity descriptors
  excluded from model inputs.
- No duplicate processed input rows across partitions.

The final model passed 37 automated audit checks.

## Project Structure

DNN_Final_Release/
    dataset/
        Li_pairs_v7.csv
        li_v4_splits.npz
    notebooks/
        01_Data_Preprocessing.ipynb
        02_DNN_Model.ipynb
        03_Model_Evaluation.ipynb
        04_SHAP_Explainability.ipynb
    model/
        model.keras
        preprocessor.pkl
        features.json
    predict.py
    feature_extraction.py
    explain.py
    sample_input.json
    model_config.json
    final_results.csv
    requirements.txt
    README.md
    .gitignore

## Installation

Tested environment: Python 3.14.3 on Windows.

Create a separate Python environment and install
the dependencies:

```bash
python -m pip install -r requirements.txt
```

The environment includes prerelease TensorFlow and
Keras versions. Compatibility on other systems
requires verification.

## Prediction

Run the following code from the release directory:

```python
import json
from predict import predict_voltage

with open("sample_input.json") as f:
    features = json.load(f)

result = predict_voltage(features)
print(result)
```

## Sample Prediction

- Charged material: LiMnF5
- Discharged material: Li2MnF5
- Actual voltage: 4.8002 V
- Predicted voltage: 4.5974 V
- Absolute error: 0.2028 V

## Explainable AI

Gradient SHAP is used to explain model predictions.

```python
import json
from explain import explain_voltage

with open("sample_input.json") as f:
    features = json.load(f)

result = explain_voltage(features)
print(result)
```

SHAP uses training samples as its reference
background and provides approximate model
attributions rather than causal physical effects.

## Feature Extraction

The feature extraction module generates:

- Elemental composition statistics
- Lithium concentration descriptors
- Crystal geometry descriptors
- Charged and discharged material properties
- Electronic and magnetic descriptors
- Magpie composition descriptors
- Reaction difference descriptors

Numerical verification was performed on 50 material
pairs with 31,400 descriptor comparisons and zero
numerical mismatches.

248 of the 250 selected features were verified.
Host density and discharged lithium concentration
were not independently verified.

## Backend Integration

The backend can import the following functions:

- predict_voltage() from predict.py
- extract_features() from feature_extraction.py
- explain_voltage() from explain.py

The prediction module accepts 645 named numerical
descriptors and returns the predicted voltage.

The raw material feature extraction module requires
charged and discharged compositions, host structure,
lithium concentrations and endpoint material data.

## Limitations

- The model is restricted to lithium-ion materials.
- Formula-only prediction is not supported.
- Prediction errors are higher for low-voltage samples.
- Domain test MAE for 0-2 V samples is 0.8453 V.
- Predictions outside the training domain should
  be treated cautiously.
- A predicted voltage inside the training range
  does not establish material applicability.
- Full raw-material-to-prediction verification
  remains pending.
- The dataset was explored during model development;
  independent external validation remains necessary.
- Predictions estimate database-derived voltages,
  not experimentally verified battery performance.

## Data Attribution

Material data originates from the Materials Project.

https://materialsproject.org/

Dataset redistribution must comply with the
applicable source terms and attribution requirements.

## Project Status

Final V7 DNN trained, evaluated and audited.

Descriptor-based prediction and SHAP explanation
modules tested successfully.

Prepared for backend integration.
## Dataset Availability

The dataset and split indices are retained locally
pending confirmation of redistribution permissions.

Descriptor-based prediction works independently
of the dataset.

The notebooks and SHAP explanation module require:

- dataset/Li_pairs_v7.csv
- dataset/li_v4_splits.npz

These files must be supplied separately through
an authorized distribution method.
