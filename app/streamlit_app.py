"""Giao diện demo.  Chạy:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from src.predict import predict_price

st.set_page_config(page_title="House Price Estimator", page_icon="🏠")
st.title("🏠 Định giá nhà – California")
st.caption("Ước lượng giá trung vị của khu dân cư kèm khoảng dự đoán 90%. Dữ liệu census 1990.")

PRESETS = {"San Francisco": (37.77, -122.42, "NEAR BAY"), "Los Angeles": (34.05, -118.24, "<1H OCEAN"),
           "San Diego": (32.72, -117.16, "NEAR OCEAN"), "Fresno (nội địa)": (36.74, -119.78, "INLAND")}
place = st.selectbox("Khu vực mẫu", list(PRESETS))
lat, lon, ocean = PRESETS[place]

c1, c2 = st.columns(2)
with c1:
    income = st.slider("Thu nhập trung vị (chục nghìn $)", 0.5, 15.0, 4.0, 0.1)
    age = st.slider("Tuổi nhà trung vị (năm)", 1, 52, 30)
    ocean = st.selectbox("Vị trí so với biển", ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"],
                         index=["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"].index(ocean))
with c2:
    households = st.number_input("Số hộ gia đình", 10, 5000, 400)
    rooms_per_hh = st.slider("Số phòng / hộ", 2.0, 10.0, 5.0, 0.1)
    population = st.number_input("Dân số", 50, 20000, 1200)

if st.button("Ước lượng giá", type="primary"):
    rooms = rooms_per_hh * households
    r = predict_price({"longitude": lon, "latitude": lat, "housing_median_age": age,
                       "total_rooms": rooms, "total_bedrooms": rooms * 0.2, "population": population,
                       "households": households, "median_income": income, "ocean_proximity": ocean})
    st.metric("Giá dự đoán", f"${r['predicted_price']:,.0f}")
    st.write(f"Khoảng 90%: **${r['interval_90_low']:,.0f} – ${r['interval_90_high']:,.0f}**")
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}))
    st.caption("Mô hình không dự đoán được nhà trên ~$500k (dữ liệu gốc bị cắt trần).")
