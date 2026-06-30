import io
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


NA_TEXT = "样本量不足，无法计算"


def read_file(uploaded_file) -> pd.DataFrame:
    """读取用户上传的 CSV 或 Excel 文件，并给出清晰的中文错误。"""
    if uploaded_file is None:
        raise ValueError("请先上传 CSV 或 Excel 文件。")

    raw = uploaded_file.getvalue()
    name = uploaded_file.name.lower()

    try:
        if name.endswith(".csv"):
            last_error = None
            for encoding in ["utf-8-sig", "gb18030", "gbk", "utf-8"]:
                try:
                    df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
                    break
                except Exception as exc:
                    last_error = exc
            else:
                raise ValueError(f"CSV 文件无法读取，请检查编码或格式。原始错误：{last_error}")
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw), sheet_name=0)
        else:
            raise ValueError("文件格式不支持，请上传 CSV、XLSX 或 XLS 文件。")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"文件读取失败，请检查文件是否损坏或格式是否正确。原始错误：{exc}") from exc

    if df.empty:
        raise ValueError("文件为空，无法进行分析。")
    return df


def split_names(text: str) -> List[str]:
    """把逗号、中文逗号、分号、空白分隔的列名拆成列表。"""
    if not text:
        return []
    names = re.split(r"[,，;；\s]+", text.strip())
    return [name.strip() for name in names if name.strip()]


def parse_reverse_items(text: str, item_cols: List[str]) -> Tuple[List[str], List[str]]:
    names = split_names(text)
    valid = [name for name in names if name in item_cols]
    unknown = [name for name in names if name and name not in item_cols]
    return valid, unknown


def parse_dimensions(text: str, item_cols: List[str]) -> Tuple[Dict[str, List[str]], List[str]]:
    """解析“维度名: Q1,Q2,Q3”格式的维度设置。"""
    dimensions: Dict[str, List[str]] = {}
    unknown: List[str] = []
    if not text.strip():
        return dimensions, unknown

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line:
            dim_name, cols_text = line.split(":", 1)
        elif "：" in line:
            dim_name, cols_text = line.split("：", 1)
        else:
            unknown.append(line)
            continue

        dim_name = dim_name.strip()
        cols = split_names(cols_text)
        valid_cols = [col for col in cols if col in item_cols]
        unknown.extend([col for col in cols if col not in item_cols])
        if dim_name and valid_cols:
            dimensions[dim_name] = valid_cols
    return dimensions, unknown


def clean_item_matrix(df: pd.DataFrame, item_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """把题目列尽量转成数值，无法转换的内容作为缺失值处理。"""
    raw = df[item_cols].copy()
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    coerced_counts = raw.notna().sum() - numeric.notna().sum()
    return numeric, coerced_counts


def reverse_score(item_df: pd.DataFrame, reverse_items: List[str], min_score: float, max_score: float) -> pd.DataFrame:
    """按照“最高分 + 最低分 - 原始分”的公式进行反向计分。"""
    scored = item_df.copy()
    for col in reverse_items:
        if col in scored.columns:
            scored[col] = max_score + min_score - scored[col]
    return scored


def build_processed_data(
    original_df: pd.DataFrame,
    scored_items: pd.DataFrame,
    dimensions: Dict[str, List[str]],
) -> pd.DataFrame:
    """生成不覆盖原始数据的处理后数据表。"""
    processed = original_df.copy()
    for col in scored_items.columns:
        processed[f"{col}_计分"] = scored_items[col]

    processed["总分"] = scored_items.sum(axis=1, min_count=1)
    processed["均分"] = scored_items.mean(axis=1, skipna=True)

    for dim_name, cols in dimensions.items():
        dim_data = scored_items[cols]
        processed[f"{dim_name}_总分"] = dim_data.sum(axis=1, min_count=1)
        processed[f"{dim_name}_均分"] = dim_data.mean(axis=1, skipna=True)
        processed[f"{dim_name}_标准差"] = dim_data.std(axis=1, ddof=1, skipna=True)

    return processed


def safe_round(value, digits: int = 3):
    if value is None or pd.isna(value):
        return np.nan
    return round(float(value), digits)


def display_value(value, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return NA_TEXT
    return f"{float(value):.{digits}f}"


def alpha_complete_data(items_df: pd.DataFrame) -> pd.DataFrame:
    """整理用于信度分析的完整个案数据。"""
    if items_df is None or items_df.shape[1] == 0:
        return pd.DataFrame()

    numeric = items_df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, numeric.notna().any(axis=0)]
    return numeric.dropna(axis=0, how="any")


def cronbach_alpha_with_n(items_df: pd.DataFrame) -> Tuple[float, int, int]:
    """手写 Cronbach's alpha，并返回实际参与计算的样本量和题目数。"""
    if items_df is None or items_df.shape[1] < 2:
        return np.nan, 0, 0

    numeric = alpha_complete_data(items_df)
    n, k = numeric.shape
    if k < 2 or n < 2:
        return np.nan, int(n), int(k)

    item_variances = numeric.var(axis=0, ddof=1)
    total_scores = numeric.sum(axis=1)
    total_variance = total_scores.var(ddof=1)
    if pd.isna(total_variance) or total_variance <= 0:
        return np.nan, int(n), int(k)

    alpha = k / (k - 1) * (1 - item_variances.sum() / total_variance)
    return float(alpha), int(n), int(k)


def cronbach_alpha(items_df: pd.DataFrame) -> float:
    """返回 Cronbach's alpha；内部使用完整个案。"""
    alpha, _, _ = cronbach_alpha_with_n(items_df)
    return alpha


def safe_pearson_with_n(x: pd.Series, y: pd.Series) -> Tuple[float, int]:
    """安全计算 Pearson 相关，并返回实际样本量。"""
    pair = pd.concat([pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")], axis=1).dropna()
    if pair.shape[0] < 3:
        return np.nan, int(pair.shape[0])
    if pair.iloc[:, 0].nunique() <= 1 or pair.iloc[:, 1].nunique() <= 1:
        return np.nan, int(pair.shape[0])
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1])), int(pair.shape[0])


def safe_pearson(x: pd.Series, y: pd.Series) -> float:
    """安全计算 Pearson 相关；无方差或样本不足时返回空值。"""
    corr, _ = safe_pearson_with_n(x, y)
    return corr


def split_half_reliability_with_n(scored_items: pd.DataFrame) -> Tuple[float, float, int]:
    """使用完整个案的奇数题和偶数题计算分半信度。"""
    numeric = alpha_complete_data(scored_items)
    if numeric.shape[1] < 2 or numeric.shape[0] < 3:
        return np.nan, np.nan, int(numeric.shape[0])

    odd_cols = numeric.columns[::2]
    even_cols = numeric.columns[1::2]
    if len(odd_cols) == 0 or len(even_cols) == 0:
        return np.nan, np.nan, int(numeric.shape[0])

    odd_total = numeric[odd_cols].sum(axis=1)
    even_total = numeric[even_cols].sum(axis=1)
    r, n = safe_pearson_with_n(odd_total, even_total)
    if pd.isna(r) or r == -1:
        return r, np.nan, n
    return r, float(2 * r / (1 + r)), n


def split_half_reliability(scored_items: pd.DataFrame) -> Tuple[float, float]:
    """兼容旧调用：返回奇偶分半相关和 Spearman-Brown 校正值。"""
    r, sb, _ = split_half_reliability_with_n(scored_items)
    return r, sb


def calculate_descriptives(scored_items: pd.DataFrame) -> pd.DataFrame:
    """计算每道题目的描述统计。"""
    rows = []
    for col in scored_items.columns:
        s = pd.to_numeric(scored_items[col], errors="coerce")
        rows.append(
            {
                "题目": col,
                "有效样本量": int(s.notna().sum()),
                "均值": safe_round(s.mean()),
                "标准差": safe_round(s.std(ddof=1)),
                "方差": safe_round(s.var(ddof=1)),
                "最小值": safe_round(s.min()),
                "最大值": safe_round(s.max()),
                "中位数": safe_round(s.median()),
                "偏度": safe_round(s.skew()),
                "峰度": safe_round(s.kurt()),
            }
        )
    return pd.DataFrame(rows)


def total_score_descriptives(processed_df: pd.DataFrame) -> pd.DataFrame:
    total = pd.to_numeric(processed_df["总分"], errors="coerce")
    mean_score = pd.to_numeric(processed_df["均分"], errors="coerce")
    return pd.DataFrame(
        [
            {
                "样本量": int(total.notna().sum()),
                "总分均值": safe_round(total.mean()),
                "总分标准差": safe_round(total.std(ddof=1)),
                "总分最小值": safe_round(total.min()),
                "总分最大值": safe_round(total.max()),
                "均分均值": safe_round(mean_score.mean()),
                "均分标准差": safe_round(mean_score.std(ddof=1)),
            }
        ]
    )


def dimension_summary(scored_items: pd.DataFrame, dimensions: Dict[str, List[str]]) -> pd.DataFrame:
    rows = []
    for dim_name, cols in dimensions.items():
        dim_data = scored_items[cols]
        dim_mean = dim_data.mean(axis=1, skipna=True)
        dim_alpha, dim_alpha_n, _ = cronbach_alpha_with_n(dim_data)
        rows.append(
            {
                "维度": dim_name,
                "题目数": len(cols),
                "有效样本量": int(dim_mean.notna().sum()),
                "维度均分均值": safe_round(dim_mean.mean()),
                "维度均分标准差": safe_round(dim_mean.std(ddof=1)),
                "维度均分最小值": safe_round(dim_mean.min()),
                "维度均分最大值": safe_round(dim_mean.max()),
                "Cronbach's alpha": safe_round(dim_alpha),
                "alpha 计算样本量": dim_alpha_n,
            }
        )
    return pd.DataFrame(rows)


def quality_check(
    raw_items: pd.DataFrame,
    scored_items: pd.DataFrame,
    min_score: float,
    max_score: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """完成缺失、超范围、直线作答、重复模式和极端总分检查。"""
    n_items = raw_items.shape[1]
    n_subjects = raw_items.shape[0]

    item_missing = pd.DataFrame(
        {
            "题目": raw_items.columns,
            "缺失人数": raw_items.isna().sum().astype(int).values,
            "缺失比例": (raw_items.isna().mean() * 100).round(2).values,
        }
    )

    out_of_range_mask = raw_items.lt(min_score) | raw_items.gt(max_score)
    range_rows = []
    for row_idx, col_idx in zip(*np.where(out_of_range_mask.to_numpy())):
        range_rows.append(
            {
                "被试序号": row_idx + 1,
                "题目": raw_items.columns[col_idx],
                "原始值": raw_items.iat[row_idx, col_idx],
            }
        )
    range_df = pd.DataFrame(range_rows, columns=["被试序号", "题目", "原始值"])

    missing_count = raw_items.isna().sum(axis=1)
    missing_rate = missing_count / n_items if n_items else pd.Series(np.nan, index=raw_items.index)
    valid_count = raw_items.notna().sum(axis=1)
    row_std = raw_items.std(axis=1, ddof=0, skipna=True)

    straight_line = (valid_count == n_items) & (row_std == 0)
    low_variance = (valid_count >= 2) & (row_std < 0.30) & ~straight_line

    pattern_keys = raw_items.apply(
        lambda row: tuple("__缺失__" if pd.isna(value) else value for value in row),
        axis=1,
    )
    duplicate_pattern = pattern_keys.duplicated(keep=False)

    total_scores = scored_items.sum(axis=1, min_count=1)
    total_std = total_scores.std(ddof=0)
    if pd.isna(total_std) or total_std == 0:
        z_scores = pd.Series(np.nan, index=total_scores.index)
        extreme_total = pd.Series(False, index=total_scores.index)
    else:
        z_scores = (total_scores - total_scores.mean()) / total_std
        extreme_total = z_scores.abs() > 3

    subject_out_of_range = out_of_range_mask.any(axis=1)
    tips = []
    for i in range(n_subjects):
        row_tips = []
        if missing_rate.iloc[i] > 0.20:
            row_tips.append("缺失较多")
        if subject_out_of_range.iloc[i]:
            row_tips.append("存在超范围值")
        if bool(straight_line.iloc[i]):
            row_tips.append("完全相同作答")
        if bool(low_variance.iloc[i]):
            row_tips.append("低变异作答，建议人工复核")
        if bool(duplicate_pattern.iloc[i]):
            row_tips.append("可能重复或高度相似作答")
        if bool(extreme_total.iloc[i]):
            row_tips.append("极端总分，建议复核")
        tips.append("；".join(row_tips) if row_tips else "未发现明显问题")

    quality_df = pd.DataFrame(
        {
            "被试序号": np.arange(1, n_subjects + 1),
            "缺失题目数": missing_count.astype(int).values,
            "缺失比例": (missing_rate * 100).round(2).values,
            "是否缺失较多": missing_rate.gt(0.20).map({True: "是", False: "否"}).values,
            "是否直线作答": straight_line.map({True: "是", False: "否"}).values,
            "是否低变异作答": low_variance.map({True: "是", False: "否"}).values,
            "是否可能重复作答": duplicate_pattern.map({True: "是", False: "否"}).values,
            "总分 z 分数": z_scores.round(3).values,
            "是否极端总分": extreme_total.map({True: "是", False: "否"}).values,
            "数据质量提示": tips,
        }
    )

    return item_missing, range_df, quality_df


def item_analysis(scored_items: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """计算删除题目后的 alpha、校正后项目总分相关和项目区分度。"""
    total_alpha, alpha_n, _ = cronbach_alpha_with_n(scored_items)
    analysis_base = alpha_complete_data(scored_items)
    total_scores = analysis_base.sum(axis=1) if not analysis_base.empty else pd.Series(dtype=float)
    valid_total = total_scores.dropna()
    n_group = int(np.floor(valid_total.shape[0] * 0.27))

    rows = []
    for col in scored_items.columns:
        item_full = scored_items[col]
        item = analysis_base[col] if col in analysis_base.columns else pd.Series(dtype=float)
        other_cols = [c for c in scored_items.columns if c != col]
        other_total = (
            analysis_base[other_cols].sum(axis=1)
            if other_cols and not analysis_base.empty
            else pd.Series(np.nan, index=analysis_base.index)
        )
        corr, corr_n = safe_pearson_with_n(item, other_total)
        if len(other_cols) >= 2 and not analysis_base.empty:
            alpha_deleted, alpha_deleted_n, _ = cronbach_alpha_with_n(analysis_base[other_cols])
        else:
            alpha_deleted, alpha_deleted_n = np.nan, 0

        if n_group >= 1 and valid_total.shape[0] >= 4:
            sorted_index = valid_total.sort_values(ascending=False).index
            high_index = sorted_index[:n_group]
            low_index = sorted_index[-n_group:]
            high_mean = item.loc[high_index].mean()
            low_mean = item.loc[low_index].mean()
            discrimination = high_mean - low_mean
        else:
            high_mean = np.nan
            low_mean = np.nan
            discrimination = np.nan

        item_std = item.std(ddof=1)
        warnings = []
        if not pd.isna(corr) and corr < 0.30:
            warnings.append("项目总分相关低于 0.30，建议检查题目表述、反向计分或维度归属")
        if not pd.isna(alpha_deleted) and not pd.isna(total_alpha) and alpha_deleted > total_alpha + 0.02:
            warnings.append("删除该题后 alpha 明显提高，建议进一步复核该题质量")
        if not pd.isna(item_std) and item_std < 0.30:
            warnings.append("题目标准差过低，区分度可能不足")

        rows.append(
            {
                "题目": col,
                "题目可用样本量": int(item_full.notna().sum()),
                "信度分析样本量": alpha_n,
                "题目均值": safe_round(item.mean()),
                "题目标准差": safe_round(item_std),
                "删除该题后的 Cronbach's alpha": safe_round(alpha_deleted),
                "删除该题 alpha 样本量": alpha_deleted_n,
                "校正后项目总分相关": safe_round(corr),
                "相关分析样本量": corr_n,
                "高分组均值": safe_round(high_mean),
                "低分组均值": safe_round(low_mean),
                "区分度差值": safe_round(discrimination),
                "项目分析预警": "；".join(warnings) if warnings else "无明显预警",
            }
        )

    return pd.DataFrame(rows), total_alpha


def reliability_table(
    scored_items: pd.DataFrame,
    dimensions: Dict[str, List[str]],
    total_alpha: float,
    split_r: float,
    split_sb: float,
    split_n: int,
) -> pd.DataFrame:
    _, total_alpha_n, _ = cronbach_alpha_with_n(scored_items)
    rows = [
        {
            "范围": "总量表",
            "指标": "Cronbach's alpha",
            "结果": safe_round(total_alpha),
            "样本量": total_alpha_n,
            "说明": alpha_interpretation(total_alpha),
        },
        {
            "范围": "总量表",
            "指标": "奇偶分半相关",
            "结果": safe_round(split_r),
            "样本量": split_n,
            "说明": "分半信度校正前的两半相关",
        },
        {
            "范围": "总量表",
            "指标": "Spearman-Brown 分半信度",
            "结果": safe_round(split_sb),
            "样本量": split_n,
            "说明": "使用 2r / (1 + r) 校正",
        },
    ]

    for dim_name, cols in dimensions.items():
        alpha, alpha_n, _ = cronbach_alpha_with_n(scored_items[cols])
        rows.append(
            {
                "范围": dim_name,
                "指标": "Cronbach's alpha",
                "结果": safe_round(alpha),
                "样本量": alpha_n,
                "说明": alpha_interpretation(alpha),
            }
        )
    return pd.DataFrame(rows)


def alpha_interpretation(alpha: float) -> str:
    if pd.isna(alpha):
        return NA_TEXT
    if alpha >= 0.90:
        return "内部一致性很高"
    if alpha >= 0.80:
        return "内部一致性良好"
    if alpha >= 0.70:
        return "内部一致性处于可接受水平"
    if alpha >= 0.60:
        return "内部一致性偏低但可作探索参考"
    return "内部一致性偏低，建议重点复核"


def run_validity_analysis(scored_items: pd.DataFrame, n_factors: int) -> Dict[str, object]:
    """尝试使用 factor_analyzer 完成 KMO、Bartlett 和探索性因子分析。"""
    try:
        from factor_analyzer import FactorAnalyzer
        from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
    except ImportError:
        return {
            "available": False,
            "success": False,
            "message": "如需使用初步效度分析，请安装 factor_analyzer：pip install factor_analyzer",
        }

    x = scored_items.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="any")
    x = x.loc[:, x.nunique(dropna=True) > 1]

    if x.shape[1] < 3:
        return {"available": True, "success": False, "message": "题目数量少于 3 或有效变异题目少于 3，不适合做因子分析。"}
    if x.shape[0] < 3:
        return {"available": True, "success": False, "message": "完整有效样本量不足，无法计算因子分析。"}

    n_factors = int(max(1, min(n_factors, x.shape[1])))

    try:
        _, kmo_model = calculate_kmo(x)
        bartlett_chi, bartlett_p = calculate_bartlett_sphericity(x)

        fa_eigen = FactorAnalyzer(rotation=None)
        fa_eigen.fit(x)
        eigenvalues, _ = fa_eigen.get_eigenvalues()

        fa = FactorAnalyzer(n_factors=n_factors, rotation="varimax")
        fa.fit(x)
        loadings = pd.DataFrame(
            fa.loadings_,
            index=x.columns,
            columns=[f"因子{i + 1}" for i in range(n_factors)],
        )
        loadings.index.name = "题目"
        loadings = loadings.reset_index()

        variance = fa.get_factor_variance()
        variance_df = pd.DataFrame(
            {
                "因子": [f"因子{i + 1}" for i in range(n_factors)],
                "特征根或方差贡献": variance[0],
                "方差解释率": variance[1],
                "累计方差解释率": variance[2],
            }
        )

        eigen_df = pd.DataFrame(
            {
                "因子序号": np.arange(1, len(eigenvalues) + 1),
                "特征根": eigenvalues,
            }
        )

        return {
            "available": True,
            "success": True,
            "message": "已使用 factor_analyzer 完成初步结构效度探索。",
            "method": "factor_analyzer",
            "complete_n": int(x.shape[0]),
            "item_n": int(x.shape[1]),
            "kmo": float(kmo_model),
            "bartlett_chi": float(bartlett_chi),
            "bartlett_p": float(bartlett_p),
            "loadings": loadings,
            "variance": variance_df,
            "eigenvalues": eigen_df,
        }
    except Exception as exc:
        fallback = fallback_validity_analysis(x, n_factors)
        if fallback.get("success"):
            fallback["message"] = "已使用兼容模式完成初步结构效度探索（基于相关矩阵的 PCA 式探索结果）。"
            fallback["raw_error"] = str(exc)
            return fallback
        return {
            "available": True,
            "success": False,
            "message": f"因子分析计算失败，可能是样本量不足、题目高度共线或缺失过多。原始错误：{exc}",
        }


def fallback_validity_analysis(x: pd.DataFrame, n_factors: int) -> Dict[str, object]:
    """当 factor_analyzer 与本地依赖不兼容时，用相关矩阵给出稳健的探索性降级结果。"""
    try:
        from scipy.stats import chi2

        corr = x.corr().to_numpy(dtype=float)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)

        inv_corr = np.linalg.pinv(corr)
        diag = np.sqrt(np.outer(np.diag(inv_corr), np.diag(inv_corr)))
        partial = -inv_corr / diag
        partial = np.nan_to_num(partial, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(partial, 0.0)

        corr_no_diag = corr.copy()
        np.fill_diagonal(corr_no_diag, 0.0)
        corr_sq_sum = np.square(corr_no_diag).sum()
        partial_sq_sum = np.square(partial).sum()
        kmo_model = corr_sq_sum / (corr_sq_sum + partial_sq_sum) if corr_sq_sum + partial_sq_sum > 0 else np.nan

        n, p = x.shape
        det_corr = max(float(np.linalg.det(corr)), 1e-12)
        bartlett_chi = -(n - 1 - (2 * p + 5) / 6) * np.log(det_corr)
        bartlett_df = p * (p - 1) / 2
        bartlett_p = float(chi2.sf(bartlett_chi, bartlett_df))

        eigenvalues, eigenvectors = np.linalg.eigh(corr)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        n_factors = int(max(1, min(n_factors, p)))
        selected_values = np.maximum(eigenvalues[:n_factors], 0)
        loadings_array = eigenvectors[:, :n_factors] * np.sqrt(selected_values)
        loadings = pd.DataFrame(
            loadings_array,
            index=x.columns,
            columns=[f"因子{i + 1}" for i in range(n_factors)],
        )
        loadings.index.name = "题目"
        loadings = loadings.reset_index()

        proportions = selected_values / p
        variance_df = pd.DataFrame(
            {
                "因子": [f"因子{i + 1}" for i in range(n_factors)],
                "特征根或方差贡献": selected_values,
                "方差解释率": proportions,
                "累计方差解释率": np.cumsum(proportions),
            }
        )

        eigen_df = pd.DataFrame(
            {
                "因子序号": np.arange(1, len(eigenvalues) + 1),
                "特征根": eigenvalues,
            }
        )

        return {
            "available": True,
            "success": True,
            "method": "fallback_pca",
            "complete_n": int(n),
            "item_n": int(p),
            "kmo": float(kmo_model),
            "bartlett_chi": float(bartlett_chi),
            "bartlett_p": bartlett_p,
            "loadings": loadings,
            "variance": variance_df,
            "eigenvalues": eigen_df,
        }
    except Exception as exc:
        return {"available": True, "success": False, "message": f"降级效度分析也未能完成：{exc}"}


def generate_report(
    processed_df: pd.DataFrame,
    scored_items: pd.DataFrame,
    total_desc: pd.DataFrame,
    item_analysis_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    range_df: pd.DataFrame,
    validity_result: Optional[Dict[str, object]],
) -> str:
    """根据当前分析结果生成课程作业风格的中文报告。"""
    n_subjects = processed_df.shape[0]
    n_items = scored_items.shape[1]
    total_row = total_desc.iloc[0].to_dict()

    total_alpha = reliability_df.loc[
        (reliability_df["范围"] == "总量表") & (reliability_df["指标"] == "Cronbach's alpha"),
        "结果",
    ].iloc[0]
    total_alpha_n = reliability_df.loc[
        (reliability_df["范围"] == "总量表") & (reliability_df["指标"] == "Cronbach's alpha"),
        "样本量",
    ].iloc[0]
    split_sb = reliability_df.loc[
        (reliability_df["范围"] == "总量表") & (reliability_df["指标"] == "Spearman-Brown 分半信度"),
        "结果",
    ].iloc[0]
    split_n = reliability_df.loc[
        (reliability_df["范围"] == "总量表") & (reliability_df["指标"] == "Spearman-Brown 分半信度"),
        "样本量",
    ].iloc[0]

    warning_items = item_analysis_df[item_analysis_df["项目分析预警"] != "无明显预警"]["题目"].tolist()
    missing_cells = int(quality_df["缺失题目数"].sum()) if "缺失题目数" in quality_df.columns else 0
    missing_many = int((quality_df["是否缺失较多"] == "是").sum())
    straight_count = int((quality_df["是否直线作答"] == "是").sum())
    low_var_count = int((quality_df["是否低变异作答"] == "是").sum())
    extreme_count = int((quality_df["是否极端总分"] == "是").sum())
    out_of_range_count = int(range_df.shape[0])

    report = []
    report.append(
        f"本次共纳入 {n_subjects} 名被试，量表共包含 {n_items} 个题目。"
        f"总分均值为 {display_value(total_row.get('总分均值'))}，总分标准差为 {display_value(total_row.get('总分标准差'))}；"
        f"均分均值为 {display_value(total_row.get('均分均值'))}，均分标准差为 {display_value(total_row.get('均分标准差'))}。"
    )
    report.append(
        f"内部一致性信度分析使用完整个案计算，总量表 Cronbach's alpha 为 {display_value(total_alpha)}"
        f"（N={total_alpha_n}），{alpha_interpretation(total_alpha)}。"
        f"奇偶分半信度经 Spearman-Brown 公式校正后为 {display_value(split_sb)}（N={split_n}）。"
    )

    if warning_items:
        shown = "、".join(warning_items[:8])
        extra = "等" if len(warning_items) > 8 else ""
        report.append(
            f"项目分析结果显示，{shown}{extra} 题目存在需要关注的指标，建议进一步检查题目表述、反向计分设置或维度归属。"
        )
    else:
        report.append("项目分析结果未发现明显需要优先处理的题目，但仍建议结合理论内容进行人工复核。")

    quality_notes = []
    if missing_cells:
        quality_notes.append(f"共有 {missing_cells} 个题目作答缺失")
    if missing_many:
        quality_notes.append(f"{missing_many} 名被试缺失比例超过 20%")
    if out_of_range_count:
        quality_notes.append(f"发现 {out_of_range_count} 个超出量表范围的作答值")
    if straight_count:
        quality_notes.append(f"{straight_count} 名被试存在完全相同作答")
    if low_var_count:
        quality_notes.append(f"{low_var_count} 名被试存在低变异作答")
    if extreme_count:
        quality_notes.append(f"{extreme_count} 名被试存在极端总分")
    report.append(
        "数据质量检查显示，"
        + ("；".join(quality_notes) + "。" if quality_notes else "未发现缺失、超范围、直线作答或极端总分问题。")
    )

    if validity_result and validity_result.get("success"):
        report.append(
            f"初步结构效度探索中，KMO 总值为 {display_value(validity_result.get('kmo'))}，"
            f"Bartlett 球形检验卡方值为 {display_value(validity_result.get('bartlett_chi'))}，"
            f"p 值为 {display_value(validity_result.get('bartlett_p'), 4)}。这些结果仅说明数据是否适合进一步探索性因子分析，不能单独证明量表有效。"
        )
    elif validity_result and validity_result.get("message"):
        report.append(f"初步结构效度分析未完成：{validity_result.get('message')}")

    report.append(
        "需要注意的是，这些结果适合课程作业、小型问卷调查和初步数据检查，不能替代正式心理测量研究。"
        "内容效度需要专家评定，效标效度需要外部标准变量，正式效度判断还应结合理论结构和研究设计。"
    )
    return "\n\n".join(report)


def make_bar_chart(labels, values, title: str, ylabel: str, color: str = "#4C78A8"):
    fig_width = max(7, min(16, len(labels) * 0.45))
    fig, ax = plt.subplots(figsize=(fig_width, 4.2))
    ax.bar(labels, values, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def make_histogram(values: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    clean = values.dropna()
    bins = min(12, max(5, int(np.sqrt(max(len(clean), 1)))))
    ax.hist(clean, bins=bins, color="#59A14F", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel("总分")
    ax.set_ylabel("人数")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def make_scree_plot(eigen_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(1, eigen_df.shape[0] + 1)
    y = eigen_df["特征根"].astype(float).values
    ax.plot(x, y, marker="o", color="#E15759")
    ax.axhline(1, color="#777777", linestyle="--", linewidth=1)
    ax.set_title("碎石图")
    ax.set_xlabel("因子序号")
    ax.set_ylabel("特征根")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def text_bytes(text: str) -> bytes:
    return text.encode("utf-8-sig")


def excel_bytes(tables: Dict[str, pd.DataFrame]) -> Optional[bytes]:
    try:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for sheet_name, table in tables.items():
                clean_name = re.sub(r"[:\\/?*\[\]]", "_", sheet_name)[:31]
                table.to_excel(writer, sheet_name=clean_name, index=False)
        return buffer.getvalue()
    except Exception:
        return None


def show_download_button(label: str, data: bytes, file_name: str, mime: str):
    st.download_button(label=label, data=data, file_name=file_name, mime=mime, use_container_width=True)


def sample_excel_bytes() -> bytes:
    """在云端没有示例文件时，动态生成一个演示 Excel 文件。"""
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
        base_score[rng.random(n_subjects) < 0.025] = np.nan
        data[item] = base_score

    buffer = io.BytesIO()
    pd.DataFrame(data).to_excel(buffer, index=False)
    return buffer.getvalue()


def default_dimensions(item_cols: List[str]) -> str:
    if all(f"Q{i}" in item_cols for i in range(1, 13)):
        return "\n".join(
            [
                "情绪识别: Q1,Q2,Q3",
                "情绪理解: Q4,Q5,Q6",
                "情绪表达: Q7,Q8,Q9",
                "情绪调节: Q10,Q11,Q12",
            ]
        )
    return ""


def main():
    st.set_page_config(page_title="心理量表数据智能分析助手", layout="wide")
    st.title("心理量表数据智能分析助手")
    st.write(
        "本工具面向心理学课程作业、小型问卷调查和量表数据初步检查场景。"
        "用户上传数据后，可以完成数据质量检查、反向计分、描述统计、项目分析、信度分析和初步结构效度分析。"
        "需要注意的是，本工具不能替代 SPSS、R 或正式心理测量研究，也不能直接判断某个量表是否有效。"
        "效度判断仍需要结合理论结构、专家评定和外部标准。"
    )

    tabs = st.tabs(
        [
            "1 数据上传",
            "2 计分设置",
            "3 数据质量检查",
            "4 描述统计与计分结果",
            "5 项目分析与信度分析",
            "6 初步效度分析",
            "7 自动报告与结果导出",
        ]
    )

    df = None
    with tabs[0]:
        uploaded_file = st.file_uploader("上传 CSV 或 Excel 文件", type=["csv", "xlsx", "xls"])
        if uploaded_file is None:
            st.info("请先上传数据文件。也可以先下载示例数据，体验完整分析流程。")
            sample_path = Path(__file__).with_name("sample_scale_data.xlsx")
            if sample_path.exists():
                sample_data = sample_path.read_bytes()
            else:
                sample_data = sample_excel_bytes()
            st.download_button(
                "下载演示数据 sample_scale_data.xlsx",
                data=sample_data,
                file_name="sample_scale_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        else:
            try:
                df = read_file(uploaded_file)
                st.success("文件读取成功。")
                st.write(f"数据规模：{df.shape[0]} 行，{df.shape[1]} 列")
                st.write("数据前 10 行：")
                st.dataframe(df.head(10), use_container_width=True)

                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    st.write("自动识别到的数值型列：")
                    st.write("、".join(numeric_cols))
                else:
                    st.warning("没有自动识别到数值型列。后续仍可手动选择题目列，系统会尽量转换为数值。")
            except ValueError as exc:
                st.error(str(exc))
                df = None

    if df is None:
        for tab in tabs[1:]:
            with tab:
                st.info("请先在“数据上传”模块上传并成功读取数据。")
        return

    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    item_cols: List[str] = []
    reverse_items: List[str] = []
    dimensions: Dict[str, List[str]] = {}
    min_score = 1.0
    max_score = 5.0
    out_of_range_as_missing = True

    with tabs[1]:
        st.subheader("计分设置")
        item_cols = st.multiselect(
            "请选择量表题目列",
            options=all_cols,
            default=numeric_cols,
            help="如果题目列没有被自动识别为数值型，也可以在这里手动选择。",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            min_score = st.number_input("量表最低分", value=1.0, step=1.0)
        with col_b:
            max_score = st.number_input("量表最高分", value=5.0, step=1.0)

        default_reverse = "Q3,Q7,Q12,Q18" if all(col in all_cols for col in ["Q3", "Q7", "Q12", "Q18"]) else ""
        reverse_text = st.text_input("反向计分题目列名，用逗号分隔", value=default_reverse, placeholder="例如：Q3,Q6,Q10")
        out_of_range_as_missing = st.checkbox(
            "统计计算时将超出量表范围的题目值按缺失处理",
            value=True,
            help="例如 1-5 分量表中出现 0 或 9，会在质量检查中标记，同时不计入总分、均分、信度和项目分析。",
        )
        dim_text = st.text_area(
            "维度设置（可选，每行一个维度）",
            value=default_dimensions(item_cols),
            placeholder="情绪识别: Q1,Q2,Q3\n情绪理解: Q4,Q5,Q6",
            height=150,
        )

        if not item_cols:
            st.warning("请先选择量表题目列。")
        elif min_score >= max_score:
            st.error("量表最低分必须小于最高分。")
        else:
            reverse_items, unknown_reverse = parse_reverse_items(reverse_text, item_cols)
            dimensions, unknown_dimensions = parse_dimensions(dim_text, item_cols)
            st.success("计分设置已读取。")
            st.write(f"已选择 {len(item_cols)} 个题目列。")
            st.write("反向计分题目：" + ("、".join(reverse_items) if reverse_items else "未设置"))
            if unknown_reverse:
                st.warning("以下反向计分列不在题目列中，已忽略：" + "、".join(unknown_reverse))
            if dimensions:
                st.write("已设置维度：")
                st.json(dimensions)
            if unknown_dimensions:
                st.warning("以下维度设置内容无法匹配题目列，已忽略：" + "、".join(unknown_dimensions))

    if not item_cols or min_score >= max_score:
        for tab in tabs[2:]:
            with tab:
                st.info("请先在“计分设置”模块选择题目列，并确认最低分小于最高分。")
        return

    raw_items, coerced_counts = clean_item_matrix(df, item_cols)
    reverse_items, _ = parse_reverse_items(reverse_text, item_cols)
    dimensions, _ = parse_dimensions(dim_text, item_cols)
    out_of_range_mask = raw_items.lt(min_score) | raw_items.gt(max_score)
    analysis_items = raw_items.mask(out_of_range_mask) if out_of_range_as_missing else raw_items
    scored_items = reverse_score(analysis_items, reverse_items, min_score, max_score)
    processed_df = build_processed_data(df, scored_items, dimensions)

    item_missing_df, range_df, quality_df = quality_check(raw_items, scored_items, min_score, max_score)
    desc_df = calculate_descriptives(scored_items)
    total_desc_df = total_score_descriptives(processed_df)
    dim_summary_df = dimension_summary(scored_items, dimensions) if dimensions else pd.DataFrame()
    item_analysis_df, total_alpha = item_analysis(scored_items)
    split_r, split_sb, split_n = split_half_reliability_with_n(scored_items)
    _, total_alpha_n, _ = cronbach_alpha_with_n(scored_items)
    reliability_df = reliability_table(scored_items, dimensions, total_alpha, split_r, split_sb, split_n)

    with tabs[2]:
        st.subheader("数据质量检查")
        converted_problem_cols = coerced_counts[coerced_counts > 0]
        if not converted_problem_cols.empty:
            st.warning("部分非数字内容已按缺失值处理：")
            converted_df = (
                converted_problem_cols.rename("无法转换为数值的数量")
                .reset_index()
                .rename(columns={"index": "题目"})
            )
            st.dataframe(converted_df, use_container_width=True)

        st.write("每个题目的缺失情况：")
        st.dataframe(item_missing_df, use_container_width=True)

        st.write("每个被试的数据质量汇总：")
        st.dataframe(quality_df, use_container_width=True)

        if range_df.empty:
            st.success("未发现超出量表范围的数值。")
        else:
            st.warning("发现超出量表范围的数值：")
            if out_of_range_as_missing:
                st.info("这些超范围值已在统计计算中按缺失值处理，但仍保留在原始上传数据列中。")
            st.dataframe(range_df, use_container_width=True)

    with tabs[3]:
        st.subheader("描述统计与计分结果")
        st.write("每题描述统计：")
        st.dataframe(desc_df, use_container_width=True)

        st.write("总分与均分描述统计：")
        st.dataframe(total_desc_df, use_container_width=True)

        if dimensions:
            st.write("维度描述统计：")
            st.dataframe(dim_summary_df, use_container_width=True)

        st.write("处理后数据前 10 行：")
        st.dataframe(processed_df.head(10), use_container_width=True)

        st.write("图表：")
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.pyplot(make_bar_chart(desc_df["题目"], desc_df["均值"], "每题均分柱状图", "均分", "#4C78A8"))
        with chart_col2:
            st.pyplot(make_bar_chart(desc_df["题目"], desc_df["标准差"], "每题标准差柱状图", "标准差", "#F28E2B"))
        chart_col3, chart_col4 = st.columns(2)
        with chart_col3:
            st.pyplot(make_histogram(processed_df["总分"], "总分分布直方图"))
        with chart_col4:
            if dimensions:
                dim_means = dim_summary_df.set_index("维度")["维度均分均值"]
                st.pyplot(make_bar_chart(dim_means.index.tolist(), dim_means.values, "各维度均分柱状图", "维度均分", "#B07AA1"))
            else:
                st.info("未设置维度，因此不绘制维度均分柱状图。")

    with tabs[4]:
        st.subheader("项目分析与信度分析")
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Cronbach's alpha", display_value(total_alpha))
        metric_col2.metric("奇偶分半相关", display_value(split_r))
        metric_col3.metric("Spearman-Brown 分半信度", display_value(split_sb))
        st.caption(
            f"口径说明：总量表 alpha、删除题目后的 alpha、校正后项目总分相关和分半信度，"
            f"均使用所有题目均有有效计分的完整个案；当前总量表完整个案 N = {total_alpha_n}。"
            "每题描述统计仍按该题自身可用样本计算。"
        )

        st.write("信度分析结果：")
        st.dataframe(reliability_df, use_container_width=True)

        st.write("项目分析表：")
        st.dataframe(item_analysis_df, use_container_width=True)

        warnings_df = item_analysis_df[item_analysis_df["项目分析预警"] != "无明显预警"]
        if warnings_df.empty:
            st.success("没有发现明显项目分析预警。")
        else:
            st.warning("以下题目建议重点复核：")
            st.dataframe(warnings_df[["题目", "项目分析预警"]], use_container_width=True)

    validity_result: Optional[Dict[str, object]] = None
    with tabs[5]:
        st.subheader("初步效度分析")
        st.warning(
            "本模块仅提供结构效度的初步探索结果。内容效度需要专家评定，效标效度需要外部标准变量，"
            "正式效度判断需要结合理论结构和研究设计。本工具不能直接证明某个量表有效。"
        )

        if scored_items.shape[1] < 3:
            st.info("题目数量少于 3，不适合做因子分析。")
            validity_result = {"success": False, "message": "题目数量少于 3，不适合做因子分析。"}
        else:
            if scored_items.shape[0] < 50:
                st.info("样本量小于 50，因子分析结果仅供课堂演示和探索参考。")
            max_factor = max(1, min(5, scored_items.shape[1]))
            n_factors = st.slider("选择提取因子数量", min_value=1, max_value=max_factor, value=1)
            validity_result = run_validity_analysis(scored_items, n_factors)

            if not validity_result.get("available", True):
                st.info(validity_result["message"])
            elif not validity_result.get("success"):
                st.warning(validity_result["message"])
            else:
                if validity_result.get("method") == "fallback_pca":
                    st.info(validity_result["message"])
                    st.caption(
                        "说明：这是因本机 Python 依赖版本不兼容而启用的备用计算路径，适合课堂展示和初步探索。"
                        "如果必须使用 factor_analyzer 原生 EFA，请按 requirements.txt 重新安装依赖。"
                    )
                    if validity_result.get("raw_error"):
                        with st.expander("查看技术细节"):
                            st.code(validity_result["raw_error"])
                else:
                    st.success(validity_result["message"])
                kmo_col, bart_col1, bart_col2 = st.columns(3)
                kmo_col.metric("KMO 总值", display_value(validity_result.get("kmo")))
                bart_col1.metric("Bartlett 卡方值", display_value(validity_result.get("bartlett_chi")))
                bart_col2.metric("Bartlett p 值", display_value(validity_result.get("bartlett_p"), 4))

                st.write("因子载荷矩阵：")
                st.dataframe(validity_result["loadings"], use_container_width=True)
                st.write("方差解释率：")
                st.dataframe(validity_result["variance"], use_container_width=True)
                st.pyplot(make_scree_plot(validity_result["eigenvalues"]))

    with tabs[6]:
        st.subheader("自动报告与结果导出")
        report = generate_report(
            processed_df,
            scored_items,
            total_desc_df,
            item_analysis_df,
            reliability_df,
            quality_df,
            range_df,
            validity_result,
        )
        st.text_area("自动生成的分析报告", value=report, height=330)

        st.write("下载 CSV / TXT 结果：")
        d1, d2, d3 = st.columns(3)
        with d1:
            show_download_button("下载处理后完整数据 CSV", csv_bytes(processed_df), "processed_scale_data.csv", "text/csv")
            show_download_button("下载每题描述统计 CSV", csv_bytes(desc_df), "item_descriptives.csv", "text/csv")
        with d2:
            show_download_button("下载项目分析表 CSV", csv_bytes(item_analysis_df), "item_analysis.csv", "text/csv")
            show_download_button("下载信度分析表 CSV", csv_bytes(reliability_df), "reliability_results.csv", "text/csv")
        with d3:
            show_download_button("下载数据质量检查表 CSV", csv_bytes(quality_df), "quality_check.csv", "text/csv")
            show_download_button("下载自动报告 TXT", text_bytes(report), "analysis_report.txt", "text/plain")

        tables = {
            "处理后数据": processed_df,
            "每题描述统计": desc_df,
            "总分描述统计": total_desc_df,
            "项目分析": item_analysis_df,
            "信度分析": reliability_df,
            "数据质量检查": quality_df,
            "超范围值": range_df if not range_df.empty else pd.DataFrame(columns=["被试序号", "题目", "原始值"]),
        }
        if dimensions:
            tables["维度描述统计"] = dim_summary_df
        if validity_result and validity_result.get("success"):
            tables["因子载荷"] = validity_result["loadings"]
            tables["方差解释率"] = validity_result["variance"]
            tables["特征根"] = validity_result["eigenvalues"]

        xlsx = excel_bytes(tables)
        if xlsx is None:
            st.info("如果需要一键导出 Excel，请安装 openpyxl：pip install openpyxl")
        else:
            show_download_button(
                "下载多表 Excel 结果",
                xlsx,
                "scale_analysis_results.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


if __name__ == "__main__":
    main()
