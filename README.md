# Định giá nhà California – dự án hồi quy end-to-end

Dự đoán giá nhà trung vị của khu dân cư kèm **khoảng dự đoán 90%**. Pipeline: EDA → feature engineering địa lý → so sánh mô hình → Optuna → khoảng dự đoán → SHAP → API + demo + Docker.

## Chạy nhanh
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.eda                       # biểu đồ EDA -> reports/
python -m src.train                     # huấn luyện (~3 phút, tự tải dữ liệu)
python -m src.train --tune 30           # tùy chọn: tối ưu Optuna 30 lần thử (lâu hơn)
pytest -q
uvicorn api.main:app --reload           # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

## Kết quả (tập test 20%, 19.675 dòng sau làm sạch)
| Mô hình | CV RMSE | Test RMSE | Test MAE | R² | MAPE |
|---|---|---|---|---|---|
| Baseline (trung vị) | $98.828 | $101.746 | $78.582 | -0.04 | 51,0% |
| Ridge | $60.655 | $64.172 | $40.746 | 0,587 | 21,9% |
| Random Forest | $44.134 | $45.392 | $28.906 | 0,793 | 15,3% |
| **XGBoost** | **$40.582** | **$41.169** | **$26.101** | **0,830** | **13,8%** |

- Khoảng dự đoán 90% (residual out-of-fold, thang log): độ phủ thực tế trên test = **90,2%**.
- Yếu tố ảnh hưởng nhất (SHAP): vị trí nội địa, thu nhập, thu nhập/số phòng, mật độ dân cư, tọa độ, khoảng cách tới thành phố lớn.

## Điểm kỹ thuật
- Dự đoán log(giá) để giảm lệch phải (`TransformedTargetRegressor`).
- KMeans cụm địa lý nằm trong Pipeline → chỉ học từ tập train, không leakage.
- Bỏ 965 dòng giá bị cắt trần ở $500.001 (giá thật không xác định).

## Hạn chế
- Dữ liệu census 1990, không dùng để định giá nhà thực tế hiện nay.
- Không dự đoán được nhà > ~$500k.
- Đơn vị là khu dân cư, không phải từng căn nhà.
- Khoảng dự đoán có độ rộng gần như đồng đều theo tỷ lệ; chưa thích ứng theo từng vùng (có thể thử conformal có chuẩn hóa hoặc quantile regression).
