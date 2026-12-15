"""Tạo biểu đồ EDA vào reports/.   Chạy: python -m src.eda"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import ROOT, TARGET, load_data

def main():
    out = ROOT / "reports"; out.mkdir(exist_ok=True)
    df = load_data()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df[TARGET], bins=50, ax=ax[0]); ax[0].set_title("Phân phối giá nhà (lệch phải)")
    sns.scatterplot(data=df.sample(3000, random_state=0), x="median_income", y=TARGET, alpha=.4, ax=ax[1])
    ax[1].set_title("Thu nhập vs giá nhà")
    fig.savefig(out / "eda_distribution.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(df.longitude, df.latitude, c=df[TARGET], s=df.population / 200, cmap="viridis", alpha=.5)
    plt.colorbar(sc, label="Giá nhà ($)"); ax.set_title("Bản đồ giá nhà (kích thước = dân số)")
    ax.set_xlabel("Kinh độ"); ax.set_ylabel("Vĩ độ")
    fig.savefig(out / "eda_map.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.drop(columns="ocean_proximity").corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    fig.savefig(out / "eda_corr.png", dpi=120, bbox_inches="tight"); plt.close(fig)
    print("Đã lưu reports/eda_*.png")

if __name__ == "__main__":
    main()
