import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)

# Медианы тренировочной выборки из ноутбука
MEDIANS = {
    "mileage": 19.3, "engine": 1248, "max_power": 81.86,
    "torque": 160, "seats": 5, "max_torque_rpm": 3000,
}


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(",", "")
    text = re.sub(r"\s*(?:\+/-|±)\s*[\d.]+", "", text)
    factor = 9.80665 if "kgm" in text else 1
    for token in ["kgm", "nm", "rpm", "@", "at", "(", ")", "-", "~", "/"]:
        text = text.replace(token, " ")
    numbers = text.split()
    torque = float(numbers[0]) * factor if numbers else np.nan
    rpm = float(numbers[-1]) if len(numbers) > 1 else np.nan
    return torque, rpm


def prepare_csv(df):
    df = df.copy()
    df["mileage"] = df["mileage"].str.extract(
        r"^\s*(\d+(?:\.\d+)?)\s*kmpl\s*$", expand=False
    ).astype(float)
    df["engine"] = df["engine"].str.split().str[0].astype(float)
    df["max_power"] = pd.to_numeric(
        df["max_power"].str.replace("bhp", "", regex=False).str.strip().replace("", np.nan)
    )
    df[["torque", "max_torque_rpm"]] = df["torque"].apply(parse_torque).apply(pd.Series)
    return df.fillna(MEDIANS)


def extract_name_features(df):
    df = df.copy()
    tokens = df["name"].str.lower().str.split()
    df["brand"] = tokens.str[0]
    df["brand_model"] = tokens.str[:2].str.join(" ")
    df["modification"] = tokens.str[2:].str.join(" ")
    return df


def generate_features(df):
    df = df.copy()
    year = df["year"] - 2000
    df["year_squared"] = year ** 2
    df["power_per_litre"] = df["max_power"] / (df["engine"] / 1000)
    df["torque_per_litre"] = df["torque"] / (df["engine"] / 1000)
    df["power_per_seat"] = df["max_power"] / df["seats"]
    df["log_km_driven"] = np.log1p(df["km_driven"])
    df["log_max_power"] = np.log1p(df["max_power"])
    df["log_engine"] = np.log1p(df["engine"])
    df["year_x_power"] = year * df["max_power"]
    df["year_x_km"] = year * df["km_driven"]
    return df


@st.cache_data
def load_train():
    return pd.read_csv(TRAIN_URL, usecols=["selling_price", "fuel", "max_power"])


with Path(__file__).with_name("best_model.pkl").open("rb") as file:
    model = pickle.load(file)

st.title("Прогноз цены автомобиля")
prediction, eda, coefficients, report = st.tabs(
    ["Прогноз", "EDA", "Коэффициенты", "Отчёт ydata"]
)

with prediction:
    uploaded = st.file_uploader("CSV в формате исходного датасета", type="csv")
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        X = prepare_csv(df)[model.feature_names_in_]
        st.dataframe(df.assign(predicted_price=model.predict(X).round(2)))

with eda:
    train = load_train()
    st.subheader("Распределение цен")
    counts, edges = np.histogram(train["selling_price"], bins=25)
    st.bar_chart(pd.DataFrame({"Цена от": edges[:-1], "Машин": counts}), x="Цена от", y="Машин")
    st.subheader("Тип топлива")
    st.bar_chart(train["fuel"].value_counts())

    st.subheader("Цена и мощность двигателя")
    power = pd.to_numeric(
        train["max_power"].str.replace("bhp", "", regex=False).str.strip(),
        errors="coerce",
    )
    price_power = pd.DataFrame({"Мощность (bhp)": power, "Цена": train["selling_price"]})
    st.scatter_chart(price_power.dropna(), x="Мощность (bhp)", y="Цена")

with coefficients:
    st.subheader("15 самых больших по модулю коэффициентов")
    names = model["preprocessor"].get_feature_names_out()
    weights = pd.Series(model["model"].coef_, index=names)
    top = weights.abs().nlargest(15).index
    st.bar_chart(weights.loc[top])

    descriptions = {
        "name": "полное название авто",
        "fuel": "тип топлива",
        "seller_type": "тип продавца",
        "transmission": "тип коробки передач",
        "owner": "категория владельца",
        "brand": "марка авто",
        "brand_model": "марка и модель",
        "modification": "модификация авто",
        "year": "год выпуска",
        "km_driven": "пробег, км",
        "mileage": "сколько км на литр",
        "engine": "объём двигателя, см³",
        "max_power": "мощность, bhp",
        "torque": "крутящий момент, Н·м",
        "seats": "число мест",
        "max_torque_rpm": "обороты при максимальном моменте",
        "year_squared": "(год выпуска − 2000)²",
        "power_per_litre": "мощность на литр объёма",
        "torque_per_litre": "момент на литр объёма",
        "power_per_seat": "мощность на одно место",
        "log_km_driven": "логарифм (пробег + 1)",
        "log_max_power": "логарифм (мощность + 1)",
        "log_engine": "логарифм (объём двигателя + 1)",
        "year_x_power": "мощность × (год − 2000)",
        "year_x_km": "пробег × (год − 2000)",
    }

    lines = []
    for name in names:
        kind, feature = name.split("__", 1)
        if kind == "spline":
            feature, index = feature.rsplit("_sp_", 1)
            description = f"{descriptions[feature]}, сплайн {index}"
        else:
            description = descriptions[feature]
        lines.append(f"- `{name}` - {description}")

    with st.expander("Описание признаков"):
        st.markdown("\n".join(lines))

with report:
    st.iframe(Path(__file__).with_name("ydata-report.html"), height=800)
