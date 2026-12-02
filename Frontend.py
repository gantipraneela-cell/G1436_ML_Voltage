import json
import numpy as np
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Metal-Ion Battery Voltage Predictor", layout="wide")
st.title("Metal-Ion Battery Electrode Voltage Predictor")


@st.cache_data(ttl=10)
def fetch_models(base_url: str) -> dict:
    resp = requests.get(f"{base_url}/models", timeout=5)
    resp.raise_for_status()
    return resp.json()


try:
    models_info = fetch_models(API_BASE_URL)
except Exception as exc:
    st.error(f"Could not reach backend at {API_BASE_URL}: {exc}")
    st.stop()

available_keys = [k for k, v in models_info.items() if v.get("loaded")]
unavailable_keys = [k for k, v in models_info.items() if not v.get("loaded")]

if not available_keys:
    st.warning("No models are currently loaded on the backend.")
    st.stop()

with st.sidebar:
    st.subheader("Model Selection")
    selected_model = st.selectbox(
        "Loaded Model",
        options=available_keys,
        format_func=lambda k: (
            f"{k} ({models_info[k]['dataset']} | {models_info[k]['algorithm']} | "
            f"{models_info[k]['expected_features']} feats)"
        ),
    )
    if unavailable_keys:
        st.caption(f"Not yet loaded: {', '.join(unavailable_keys)}")

spec = models_info[selected_model]
expected_len = int(spec["expected_features"])
st.info(
    f"**Selected:** `{selected_model}` — Dataset: `{spec['dataset']}`, "
    f"Algorithm: `{spec['algorithm']}`, Expected features: **{expected_len}**"
)

input_mode = st.radio(
    "Feature Input Method",
    ["Quick Fill (Zeros / Random Test)", "Paste JSON or Comma-Separated Numbers"],
    horizontal=True,
)

features: list[float] | None = None

if input_mode == "Quick Fill (Zeros / Random Test)":
    preset = st.selectbox("Preset Vector", ["All Zeros (0.0)", "Small Random Normal (mean=0, std=0.5)"])
    if preset == "All Zeros (0.0)":
        features = [0.0] * expected_len
    else:
        rng = np.random.default_rng(42)
        features = rng.normal(0.0, 0.5, size=expected_len).round(6).tolist()
    st.caption(f"Generated {len(features)} values for `{selected_model}`.")
else:
    raw_text = st.text_area(
        f"Enter {expected_len} numbers (JSON list `[...]` or comma/space-separated)",
        height=140,
        placeholder=", ".join(["0.0"] * min(expected_len, 8)) + ", ...",
    )
    if raw_text.strip():
        try:
            stripped = raw_text.strip()
            parsed = json.loads(stripped) if stripped.startswith("[") else [
                float(x) for x in stripped.replace(",", " ").split()
            ]
            if not isinstance(parsed, list):
                st.error("Input must be a list of numbers.")
            else:
                features = [float(x) for x in parsed]
                if len(features) != expected_len:
                    st.warning(f"Expected {expected_len} features, got {len(features)}.")
        except ValueError as exc:
            st.error(f"Could not parse numbers: {exc}")

if st.button("Predict Voltage", type="primary"):
    if features is None or len(features) != expected_len:
        st.error(f"Please provide exactly {expected_len} valid numeric features for `{selected_model}`.")
    else:
        try:
            resp = requests.post(
                f"{API_BASE_URL}/predict",
                json={"model": selected_model, "features": features},
                timeout=15,
            )
            if resp.status_code != 200:
                st.error(f"API error ({resp.status_code}): {resp.text}")
            else:
                data = resp.json()
                st.metric(
                    label=f"Predicted Voltage ({data['model']})",
                    value=f"{data['predicted_voltage_v']:.4f} V",
                )
                st.json(data)
        except Exception as exc:
            st.error(f"Request failed: {exc}")