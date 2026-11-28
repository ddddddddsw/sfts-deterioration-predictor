```
# SFTS In-Hospital Clinical Deterioration Predictor

A Streamlit application that uses a trained support vector machine
(SVM) model to estimate the risk of in-hospital clinical deterioration
in patients with severe fever with thrombocytopenia syndrome (SFTS).

Clinical deterioration is defined as in-hospital death or receipt of
organ support, including vasopressors, invasive mechanical ventilation,
or newly initiated renal replacement therapy.

## Features

- Individual risk prediction using six admission predictors.
- High- or low-risk classification at a probability threshold of 0.2153.
- Predicted outcome probability chart.
- Individual SHAP waterfall plot explaining contributions to the
  predicted probability of clinical deterioration.

## Required Files

Place the following files in the same directory:

- `web.py`: Streamlit application.
- `svm_model.pkl`: Trained SVM model.
- `shap_background.csv`: Training data used as the SHAP background.
- `requirements.txt`: Python dependencies.
- `README.md`: Project documentation.

## Input Variables

| Predictor | Unit |
|-----------|------|
| Platelet count (PLT) | ×10⁹/L |
| Activated partial thromboplastin time (APTT) | s |
| Procalcitonin (PCT) | ng/mL |
| Creatinine (CREA) | µmol/L |
| Monocyte count (MONO) | ×10⁹/L |
| SFTSV RNA load | TCID₅₀/mL |

Enter the original SFTSV RNA load as a positive value.
The application automatically applies a log10 transformation.
Do not enter an already log-transformed viral load.

## SHAP Background Data

The background file contains all training patients and exactly
the following six columns, in this order:

```text
PLT,APTT,PCT,CREA,MONO,SFTSV_RNA_load
```

Values must match the preprocessing used during model training.
In this file, `SFTSV_RNA_load` must already be log10-transformed.

Do not include outcome labels, patient identifiers, or an index column.

The application uses KernelExplainer to explain the predicted
probability of outcome class 1. Red contributions increase the
predicted probability relative to the background reference;
blue contributions decrease it.



## Run Locally

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the application:

```bash
python -m streamlit run web.py
```

Enter all six laboratory measurements and click **Make Prediction**.

## Deploy on Streamlit Community Cloud

1. Upload the required files to a GitHub repository.
2. Open https://streamlit.io/cloud and sign in.
3. Select the repository and the `master` branch.
4. Set the main file path to `web.py`.
5. In Advanced settings, select a Python version compatible
   with the dependencies and the model training environment.
6. Deploy the application.

## Interpretation and Intended Use

Predicted probabilities of 0.2153 or higher are classified as high risk;
lower probabilities are classified as low risk.

SHAP values explain contributions to the model prediction
and do not represent causal effects.

This application is intended for research use.
The model has undergone internal validation, but external validation
is needed before routine clinical implementation.
Predictions do not replace clinical judgment.
A low-risk classification does not exclude subsequent deterioration.
