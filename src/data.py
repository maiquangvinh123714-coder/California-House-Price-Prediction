"""Tải và làm sạch dữ liệu California Housing (1990 census)."""
from pathlib import Path
import urllib.request
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "housing.csv"
DATA_URL = ("https://raw.githubusercontent.com/ageron/handson-ml2/master/"
            "datasets/housing/housing.csv")
TARGET = "median_house_value"
PRICE_CAP = 500_001   # dữ liệu gốc cắt trần giá ở mức này (censored)


def download_data(path: Path = RAW_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Đang tải dữ liệu về {path} ...")
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng trùng và các dòng giá bị cắt trần (giá thật không xác định).

    Lưu ý: bỏ các dòng này nghĩa là mô hình không dự đoán được nhà > 500k$.
    Đây là hạn chế cần ghi rõ trong báo cáo.
    """
    df = df.drop_duplicates().copy()
    if TARGET in df.columns:
        df = df[df[TARGET] < PRICE_CAP]
    return df.reset_index(drop=True)


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    return clean_data(pd.read_csv(download_data(path)))
