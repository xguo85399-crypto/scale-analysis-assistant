import numpy as np
import pandas as pd


def generate_sample_data(output_path: str = "sample_scale_data.xlsx") -> pd.DataFrame:
    """生成适合课堂演示的模拟心理量表数据。"""
    rng = np.random.default_rng(20260611)
    n_subjects = 50
    item_names = [f"Q{i}" for i in range(1, 21)]
    reverse_items = {"Q3", "Q7", "Q12", "Q18"}

    latent = rng.normal(0, 1, n_subjects)
    data = {
        "性别": rng.choice(["男", "女"], size=n_subjects, p=[0.46, 0.54]),
        "年级": rng.choice(["大一", "大二", "大三", "大四"], size=n_subjects, p=[0.28, 0.30, 0.24, 0.18]),
    }

    for item in item_names:
        noise = rng.normal(0, 0.9, n_subjects)
        base_score = np.rint(3 + 0.75 * latent + noise).astype(float)
        base_score = np.clip(base_score, 1, 5)

        if item in reverse_items:
            base_score = 6 - base_score

        missing_mask = rng.random(n_subjects) < 0.025
        base_score[missing_mask] = np.nan
        data[item] = base_score

    df = pd.DataFrame(data)
    df.to_excel(output_path, index=False)
    return df


if __name__ == "__main__":
    generate_sample_data()
    print("已生成示例数据：sample_scale_data.xlsx")
