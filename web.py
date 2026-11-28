import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import shap
from threading import Lock

# Configure the page
st.set_page_config(
    page_title="SFTS In-Hospital Clinical Deterioration Predictor",
    layout="centered"
)


# Define a helper function for vertical spacing
def VSpace(px):
    """Insert vertical spacing in the main page."""
    st.markdown(
        f'<div style="margin-top: {px}px;"></div>',
        unsafe_allow_html=True
    )


MODEL_PATH = Path(__file__).resolve().parent / "svm_model.pkl"

FEATURE_NAMES = [
    "PLT",
    "APTT",
    "PCT",
    "CREA",
    "MONO",
    "SFTSV_RNA_load"
]

THRESHOLD = 0.2153


# Load and cache the trained SVM model
@st.cache_resource
def load_svm_model(path):
    """Load a trusted model saved using pickle."""
    with open(path, "rb") as file:
        return pickle.load(file)


st.title("SFTS In-Hospital Clinical Deterioration Predictor")

if not MODEL_PATH.is_file():
    st.error("The model file was not found. Please check MODEL_PATH.")
    st.stop()

model = load_svm_model(str(MODEL_PATH))

# Background data: all training patients, six predictors
BACKGROUND_PATH = (
    Path(__file__).resolve().parent / "shap_background.csv"
)


@st.cache_resource
def load_shap_explainer(model_path, background_path):
    svm_model = load_svm_model(model_path)

    background = pd.read_csv(background_path)

    # Check feature names and order
    if list(background.columns) != FEATURE_NAMES:
        raise ValueError(
            "Background feature names and order must match FEATURE_NAMES exactly."
        )

    background = background.astype(float)

    if background.empty:
        raise ValueError("Background data must not be empty.")

    if not np.isfinite(background.to_numpy()).all():
        raise ValueError(
            "Background data contain missing or non-finite values."
        )

    if svm_model.n_features_in_ != background.shape[1]:
        raise ValueError(
            "The background feature count does not match the model."
        )

    if hasattr(svm_model, "feature_names_in_"):
        if list(svm_model.feature_names_in_) != FEATURE_NAMES:
            raise ValueError(
                "Feature names or order do not match those used during training."
            )

    classes = list(svm_model.classes_)

    if len(classes) != 2 or 0 not in classes or 1 not in classes:
        raise ValueError("The model must use outcome labels 0 and 1.")

    positive_index = classes.index(1)

    # Explain only the probability of outcome class 1
    def predict_positive_probability(data):
        frame = pd.DataFrame(
            np.asarray(data),
            columns=FEATURE_NAMES
        )
        return svm_model.predict_proba(frame)[:, positive_index]

    # Use the complete background dataset without sampling
    explainer = shap.KernelExplainer(
        predict_positive_probability,
        background,
        link="identity"
    )

    return explainer, Lock()


# Collect laboratory values in the sidebar
st.sidebar.header("Patient Data")

PLT = st.sidebar.number_input(
    "PLT (×10⁹/L)",
    min_value=0.0,
    value=None,
    format="%.2f"
)

APTT = st.sidebar.number_input(
    "APTT (s)",
    min_value=0.0,
    value=None,
    format="%.2f"
)

PCT = st.sidebar.number_input(
    "PCT (ng/mL)",
    min_value=0.0,
    value=None,
    format="%.3f"
)

CREA = st.sidebar.number_input(
    "CREA (µmol/L)",
    min_value=0.0,
    value=None,
    format="%.2f"
)

MONO = st.sidebar.number_input(
    "MO (×10⁹/L)",
    min_value=0.0,
    value=None,
    format="%.3f"
)

rna_raw = st.sidebar.number_input(
    "SFTSV RNA load (TCID₅₀/mL)",
    min_value=0.0,
    value=None,
    placeholder="Enter the original viral load",
    format="%.4f"
)

st.sidebar.caption(
    "Enter the original viral load. "
    "The app applies log₁₀ transformation automatically."
)


# Display the prediction section
VSpace(20)
st.markdown("---")
st.subheader("Predict the Risk of in-hospital clinical deterioration")

if st.button("Make Prediction"):

    # Check input completeness and validity
    input_values = [PLT, APTT, PCT, CREA, MONO, rna_raw]

    if any(value is None for value in input_values):
        st.warning("Please enter all six laboratory values.")
        st.stop()

    if not np.all(np.isfinite(input_values)):
        st.error("All inputs must be finite numbers.")
        st.stop()

    if rna_raw <= 0:
        st.error("SFTSV RNA load must be greater than zero.")
        st.stop()

    if any(value < 0 for value in [PLT, APTT, PCT, CREA, MONO]):
        st.error("Laboratory values cannot be negative.")
        st.stop()

    # Apply log10 transformation to viral load without standardization
    SFTSV_RNA = float(np.log10(rna_raw))

    # Match the feature names and order used during model training
    features = pd.DataFrame(
        [[PLT, APTT, PCT, CREA, MONO, SFTSV_RNA]],
        columns=FEATURE_NAMES
    )

    # Verify class labels and input compatibility
    classes = list(model.classes_)

    if len(classes) != 2 or 0 not in classes or 1 not in classes:
        st.error("The model must use outcome labels 0 and 1.")
        st.stop()

    if model.n_features_in_ != features.shape[1]:
        st.error("The input feature count does not match the model.")
        st.stop()

    if hasattr(model, "feature_names_in_"):
        if list(model.feature_names_in_) != FEATURE_NAMES:
            st.error(
                "The input feature names or order do not match the model."
            )
            st.stop()

    # Obtain probabilities for both outcome classes
    predicted_proba = model.predict_proba(features)[0]

    probability_positive = float(
        predicted_proba[classes.index(1)]
    )
    probability_negative = float(
        predicted_proba[classes.index(0)]
    )

    # Apply the threshold selected in the training set
    predicted_class = int(probability_positive >= THRESHOLD)
    probability = probability_positive * 100

    # Display the predicted risk and classification
    st.metric(
        "Predicted Probability of in-hospital clinical deterioration",
        f"{probability:.1f}%"
    )

    risk_label = "High risk" if predicted_class == 1 else "Low risk"

    st.write(f"**Risk classification:** {risk_label}")
    st.caption(f"Classification threshold: {THRESHOLD:.4f}")

    # Plot the predicted probabilities
    sample_prob = {
        "No severe disease progression": probability_negative,
        "Severe disease progression": probability_positive
    }

    fig, ax = plt.subplots(figsize=(7, 2.5))

    bars = ax.barh(
        list(sample_prob.keys()),
        list(sample_prob.values()),
        height=0.55,
        color=["#81ABD3", "#E7A5A5"],
        edgecolor="white"
    )

    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted probability", fontsize=10)
    ax.set_title("Predicted Outcome Probabilities", fontsize=12)
    ax.tick_params(axis="both", labelsize=9)
    ax.invert_yaxis()

    # Position probability labels within the plot boundaries
    for bar, value in zip(bars, sample_prob.values()):
        inside = value >= 0.85

        ax.text(
            value - 0.02 if inside else value + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            ha="right" if inside else "left",
            fontsize=10
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
        # --------------------------------------------------------
    # Individual SHAP waterfall plot
    # --------------------------------------------------------
    VSpace(30)
    st.subheader("Individual SHAP Explanation")

    if not BACKGROUND_PATH.is_file():
        st.error(
            "SHAP background data were not found. "
            "Please include shap_background.csv."
        )
    else:
        with st.spinner("Generating the SHAP waterfall plot..."):
            explainer, shap_lock = load_shap_explainer(
                str(MODEL_PATH),
                str(BACKGROUND_PATH)
            )

            # Protect the shared cached explainer during calculation
            with shap_lock:
                shap_values = explainer.shap_values(
                    features,
                    nsamples=64,
                    l1_reg=0.0
                )

                contributions = np.asarray(
                    shap_values,
                    dtype=float
                ).reshape(-1)

                base_value = float(
                    np.asarray(explainer.expected_value).item()
                )

            if contributions.size != len(FEATURE_NAMES):
                raise ValueError(
                    "The SHAP output dimension does not match the number of predictors."
                )

            # Check that SHAP contributions reconstruct the prediction
            reconstructed_probability = (
                base_value + contributions.sum()
            )

            if not np.isclose(
                reconstructed_probability,
                probability_positive,
                atol=1e-5,
                rtol=1e-5
            ):
                raise RuntimeError(
                    "The SHAP explanation does not match the current predicted probability."
                )

            explanation = shap.Explanation(
                values=contributions,
                base_values=base_value,
                data=features.iloc[0].to_numpy(dtype=float),
                feature_names=FEATURE_NAMES
            )

            shap.plots.waterfall(
                explanation,
                max_display=6,
                show=False
            )

            shap_fig = plt.gcf()
            st.pyplot(shap_fig)
            plt.close(shap_fig)

        st.caption(
            "E[f(X)] is the mean predicted probability in the "
            "training background data. Red contributions increase "
            "the predicted probability, while blue contributions "
            "decrease it. SFTSV_RNA_load is displayed on the log10 scale."
        )


    # Provide an explanation of the risk classification
    if predicted_class == 1:
        st.warning(
            f"Predicted risk: {probability:.1f}%. "
            "The patient is classified as high risk "
            "at the selected threshold."
        )
    else:
        st.info(
            f"Predicted risk: {probability:.1f}%. "
            "The patient is classified as low risk "
            "at the selected threshold. "
            "A low-risk classification does not exclude "
            "subsequent deterioration."
        )

    st.caption(
        "This research model supports risk assessment "
        "and does not replace clinical judgment."
    )

    # Display the values supplied to the model
    with st.expander("View model input"):
        st.dataframe(features, hide_index=True)
        st.caption(
            "SFTSV_RNA_load is expressed as log₁₀(TCID₅₀/mL). "
            "The other predictors retain their original units."
        )
