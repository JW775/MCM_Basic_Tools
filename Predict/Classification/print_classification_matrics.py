import numpy as np
import pandas as pd


def print_classification_metrics(
    metrics,
    classes=None,
    title="Classification Metrics",
    decimals=4,
    show_confusion_matrix=True,
):
    """
    格式化打印由 build_classification_metrics 生成的指标字典

    Parameters
    ----------
    metrics : dict
        包含 train_* / test_* / confusion_matrix / accuracy_gap 的字典
    classes : array-like or None, default=None
        类别标签列表；若传入，可为混淆矩阵显示更清晰的行列表头
    title : str, default='Classification Metrics'
        打印区块标题
    decimals : int, default=4
        浮点数保留小数位数
    show_confusion_matrix : bool, default=True
        是否同时打印测试集混淆矩阵表格
    """
    fmt = f".{decimals}f"

    def _fmt_val(val):
        if val is None:
            return "N/A"
        if isinstance(val, (float, np.floating)):
            if np.isnan(val):
                return "NaN"
            return format(float(val), fmt)
        return str(val)

    # 自动识别前缀（如 train / test，或 Train / Test）
    prefixes = []
    for key in metrics:
        if key.endswith("_accuracy"):
            prefixes.append(key[: -len("_accuracy")])

    # 指标展示顺序（按任务类型整理）
    ordered_suffixes = [
        "accuracy",
        "log_loss",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "roc_auc_ovr_macro",
    ]

    print(f"\n{'=' * 60}")
    print(f" {title}")
    print(f"{'=' * 60}")

    for prefix in prefixes:
        print(f"\n[{prefix}]")
        printed_keys = set()

        for suffix in ordered_suffixes:
            full_key = f"{prefix}_{suffix}"
            if full_key in metrics:
                print(f"  {full_key:<28}: {_fmt_val(metrics[full_key])}")
                printed_keys.add(full_key)

        # 若有其他自定义新增的 prefix_* 指标，也一并补打出来
        for k, v in metrics.items():
            if k.startswith(f"{prefix}_") and k not in printed_keys:
                print(f"  {k:<28}: {_fmt_val(v)}")

    # 诊断与汇总项
    diag_keys = ["accuracy_gap"]
    extra_top_keys = [
        k
        for k in metrics
        if not any(k.startswith(f"{p}_") for p in prefixes)
        and k not in {"confusion_matrix", "coef_table", "accuracy_gap"}
    ]

    if diag_keys or extra_top_keys:
        print("\n[Summary / Diagnostics]")
        for k in diag_keys + extra_top_keys:
            if k in metrics:
                print(f"  {k:<28}: {_fmt_val(metrics[k])}")

    # 混淆矩阵表格
    cm = metrics.get("confusion_matrix")
    if show_confusion_matrix and cm is not None:
        cm_arr = np.asarray(cm)
        n_cls = cm_arr.shape[0]
        if classes is not None and len(classes) == n_cls:
            labels = [str(c) for c in classes]
        else:
            labels = [f"Class_{i}" for i in range(n_cls)]

        cm_df = pd.DataFrame(
            cm_arr,
            index=[f"True_{lbl}" for lbl in labels],
            columns=[f"Pred_{lbl}" for lbl in labels],
        )
        print("\n[Test Confusion Matrix]")
        print(cm_df.to_string())

    print(f"{'=' * 60}\n")