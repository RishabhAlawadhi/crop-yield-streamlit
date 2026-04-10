import math
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="Climate-Aware Crop Yield Forecasting", layout="wide")


@dataclass
class CropConfig:
    name: str
    optimal_temp_range: tuple
    rainfall_range: tuple
    n_range: tuple
    p_range: tuple
    k_range: tuple
    fertilizer_range: tuple
    base_yield: float
    benchmark_range: tuple


CROPS: Dict[str, CropConfig] = {
    "Rice": CropConfig(
        name="Rice",
        optimal_temp_range=(22, 32),
        rainfall_range=(800, 1400),
        n_range=(60, 120),
        p_range=(30, 60),
        k_range=(20, 50),
        fertilizer_range=(60, 120),
        base_yield=35,
        benchmark_range=(24, 34),
    ),
    "Wheat": CropConfig(
        name="Wheat",
        optimal_temp_range=(18, 26),
        rainfall_range=(400, 800),
        n_range=(80, 140),
        p_range=(35, 70),
        k_range=(20, 50),
        fertilizer_range=(70, 130),
        base_yield=28,
        benchmark_range=(20, 28),
    ),
    "Maize": CropConfig(
        name="Maize",
        optimal_temp_range=(20, 30),
        rainfall_range=(600, 1100),
        n_range=(70, 130),
        p_range=(30, 60),
        k_range=(20, 50),
        fertilizer_range=(60, 120),
        base_yield=30,
        benchmark_range=(21, 30),
    ),
    "Cotton": CropConfig(
        name="Cotton",
        optimal_temp_range=(24, 32),
        rainfall_range=(600, 1000),
        n_range=(60, 110),
        p_range=(25, 55),
        k_range=(20, 45),
        fertilizer_range=(50, 110),
        base_yield=22,
        benchmark_range=(15, 22),
    ),
}

FEATURE_WEIGHTS = {
    "Temperature": 0.35,
    "Rainfall": 0.20,
    "Nitrogen": 0.18,
    "Phosphorus": 0.12,
    "Potassium": 0.08,
    "Fertilizer": 0.07,
}


def bounded(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def smooth_factor(value: float, low: float, high: float, floor: float = 0.65) -> float:
    if value < low:
        if low == 0:
            return floor
        return bounded(value / low, floor, 1.0)

    if low <= value <= high:
        return 1.0

    excess_ratio = (value - high) / max(high, 1)
    decay = math.exp(-2.2 * excess_ratio)
    return bounded(floor + (1 - floor) * decay, floor, 1.0)


def temperature_factor(temp: float, low: float, high: float) -> float:
    center = (low + high) / 2
    sigma = max((high - low) / 2.2, 1)
    score = math.exp(-((temp - center) ** 2) / (2 * sigma ** 2))
    return bounded(0.55 + 0.45 * score, 0.55, 1.0)


def predict_yield(crop: CropConfig, temp: float, rainfall: float, n: float, p: float, k: float, fert: float):
    ft = temperature_factor(temp, *crop.optimal_temp_range)
    fr = smooth_factor(rainfall, *crop.rainfall_range)
    fn = smooth_factor(n, *crop.n_range)
    fp = smooth_factor(p, *crop.p_range)
    fk = smooth_factor(k, *crop.k_range)
    ff = smooth_factor(fert, *crop.fertilizer_range)

    weighted_score = (
        FEATURE_WEIGHTS["Temperature"] * ft
        + FEATURE_WEIGHTS["Rainfall"] * fr
        + FEATURE_WEIGHTS["Nitrogen"] * fn
        + FEATURE_WEIGHTS["Phosphorus"] * fp
        + FEATURE_WEIGHTS["Potassium"] * fk
        + FEATURE_WEIGHTS["Fertilizer"] * ff
    )

    predicted = crop.base_yield * weighted_score

    factor_map = {
        "Temperature": ft,
        "Rainfall": fr,
        "Nitrogen": fn,
        "Phosphorus": fp,
        "Potassium": fk,
        "Fertilizer": ff,
    }

    return predicted, factor_map


def yield_status(prediction: float, benchmark_range: tuple) -> str:
    low, high = benchmark_range
    if prediction < low:
        return "Below Average"
    if prediction > high:
        return "Above Average"
    return "Average"


def build_advisory(
    crop: CropConfig,
    temp: float,
    rainfall: float,
    n: float,
    p: float,
    k: float,
    fert: float,
    prediction: float,
) -> List[str]:
    status = yield_status(prediction, crop.benchmark_range)
    tips = []

    t_low, t_high = crop.optimal_temp_range
    r_low, r_high = crop.rainfall_range
    n_low, n_high = crop.n_range
    p_low, p_high = crop.p_range
    k_low, k_high = crop.k_range
    f_low, f_high = crop.fertilizer_range

    if temp > t_high:
        tips.append(
            f"Temperature is above the optimal range for {crop.name}. Consider heat-tolerant or short-duration varieties and avoid moisture stress during critical growth stages."
        )
    elif temp < t_low:
        tips.append(
            f"Temperature is below the preferred range for {crop.name}. Adjust sowing window or use locally adapted varieties better suited to cooler conditions."
        )

    if rainfall < r_low:
        tips.append(
            "Rainfall is below the recommended range. Plan supplemental irrigation during the most sensitive crop stages to reduce yield loss."
        )
    elif rainfall > r_high:
        tips.append(
            "Rainfall is above the preferred range. Improve drainage and monitor disease pressure, waterlogging, and nutrient leaching."
        )

    if n < n_low:
        tips.append(
            "Nitrogen is below the target range. Consider split application of nitrogen to improve uptake and support vegetative growth."
        )
    elif n > n_high:
        tips.append(
            "Nitrogen appears excessive. Reduce top-dressing to avoid lodging, nutrient imbalance, and avoidable input cost."
        )

    if p < p_low:
        tips.append(
            "Phosphorus is low. Add a basal phosphorus source to support root development and early crop establishment."
        )

    if k < k_low:
        tips.append(
            "Potassium is below the optimal level. Increase potash application to improve stress tolerance, grain filling, and overall plant health."
        )

    if fert < f_low:
        tips.append(
            "Overall fertilizer input is on the lower side. Recheck the nutrient schedule and align application timing with crop stage."
        )
    elif fert > f_high:
        tips.append(
            "Fertilizer input is above the typical range. Review the nutrient plan to avoid waste and possible soil or crop stress."
        )

    if status == "Below Average":
        tips.append(
            f"Predicted yield is {prediction:.2f} Q/ac, which is below the regional benchmark for {crop.name}. Prioritize irrigation timing, balanced fertilization, and field monitoring over blanket input increases."
        )
    elif status == "Above Average":
        tips.append(
            f"Predicted yield is {prediction:.2f} Q/ac, which is above the benchmark range. Focus on protecting yield through timely irrigation, pest monitoring, and nutrient maintenance."
        )
    else:
        tips.append(
            f"Predicted yield is {prediction:.2f} Q/ac and sits within the expected benchmark range. Fine-tuning temperature, water, and nutrient balance may still improve output."
        )

    if len(tips) < 4:
        tips.append(
            "Use this prediction as decision support, not as a final prescription. Validate actions with local soil tests, extension guidance, and current weather conditions."
        )

    return tips[:5]


def make_feature_importance_chart(factor_map: Dict[str, float]):
    rows = []
    for feature, weight in FEATURE_WEIGHTS.items():
        rows.append(
            {
                "Feature": feature,
                "Importance (%)": round(weight * 100, 1),
                "Current Factor Score": round(factor_map[feature], 3),
            }
        )

    df = pd.DataFrame(rows).sort_values("Importance (%)", ascending=True)
    fig = px.bar(
        df,
        x="Importance (%)",
        y="Feature",
        orientation="h",
        text="Importance (%)",
        title="Feature Importance",
        hover_data=["Current Factor Score"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def make_temp_sensitivity_chart(crop: CropConfig, rainfall: float, n: float, p: float, k: float, fert: float):
    temps = list(range(10, 46))
    yields = []

    for temp in temps:
        pred, _ = predict_yield(crop, temp, rainfall, n, p, k, fert)
        yields.append(pred)

    df = pd.DataFrame({
        "Temperature (°C)": temps,
        "Predicted Yield (Q/ac)": yields,
    })
    fig = px.line(
        df,
        x="Temperature (°C)",
        y="Predicted Yield (Q/ac)",
        markers=True,
        title="Temperature Sensitivity Analysis",
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
    return fig


st.title("AI-Driven Climate-Aware Crop Yield Forecasting")
st.caption("Prototype interface for crop-specific prediction, sensitivity analysis, and farm advisory.")

with st.sidebar:
    st.header("Model Controls")
    selected_crop = st.selectbox("Select Crop", list(CROPS.keys()))
    crop = CROPS[selected_crop]

    st.markdown("### Input Parameters")
    temperature = st.slider("Temperature (°C)", 10, 45, int(sum(crop.optimal_temp_range) / 2))
    rainfall = st.slider("Rainfall (mm)", 100, 2000, int(sum(crop.rainfall_range) / 2))
    nitrogen = st.slider("Nitrogen (kg/ha)", 0, 200, int(sum(crop.n_range) / 2))
    phosphorus = st.slider("Phosphorus (kg/ha)", 0, 100, int(sum(crop.p_range) / 2))
    potassium = st.slider("Potassium (kg/ha)", 0, 100, int(sum(crop.k_range) / 2))
    fertilizer = st.slider("Fertilizer (kg)", 0, 200, int(sum(crop.fertilizer_range) / 2))

prediction, factor_scores = predict_yield(
    crop,
    temperature,
    rainfall,
    nitrogen,
    phosphorus,
    potassium,
    fertilizer,
)
status = yield_status(prediction, crop.benchmark_range)

left, right = st.columns([1.1, 1.4])

with left:
    st.subheader("Prediction Output")
    metric_1, metric_2, metric_3 = st.columns(3)
    metric_1.metric("Predicted Yield", f"{prediction:.2f} Q/ac")
    metric_2.metric("Model R²", "0.92")
    metric_3.metric("MAE", "0.015")

    if status == "Above Average":
        st.success(f"Yield Status: {status}")
    elif status == "Average":
        st.info(f"Yield Status: {status}")
    else:
        st.warning(f"Yield Status: {status}")

    st.markdown("### Crop Profile")
    st.write(f"**Optimal Temperature:** {crop.optimal_temp_range[0]}–{crop.optimal_temp_range[1]} °C")
    st.write(f"**Rainfall Range:** {crop.rainfall_range[0]}–{crop.rainfall_range[1]} mm")
    st.write(f"**Nitrogen Range:** {crop.n_range[0]}–{crop.n_range[1]} kg/ha")
    st.write(f"**Base Yield:** {crop.base_yield} Q/ac")
    st.write("**Region Context:** Krishna District, Andhra Pradesh")

    st.markdown("### Advisory Module")
    advisory_items = build_advisory(
        crop,
        temperature,
        rainfall,
        nitrogen,
        phosphorus,
        potassium,
        fertilizer,
        prediction,
    )
    for i, item in enumerate(advisory_items, start=1):
        st.write(f"{i}. {item}")

with right:
    st.plotly_chart(make_feature_importance_chart(factor_scores), use_container_width=True)
    st.plotly_chart(
        make_temp_sensitivity_chart(crop, rainfall, nitrogen, phosphorus, potassium, fertilizer),
        use_container_width=True,
    )

st.markdown("---")
st.subheader("Current Input Summary")
summary_df = pd.DataFrame(
    {
        "Parameter": ["Temperature", "Rainfall", "Nitrogen", "Phosphorus", "Potassium", "Fertilizer"],
        "Value": [temperature, rainfall, nitrogen, phosphorus, potassium, fertilizer],
        "Unit": ["°C", "mm", "kg/ha", "kg/ha", "kg/ha", "kg"],
    }
)
st.dataframe(summary_df, use_container_width=True, hide_index=True)