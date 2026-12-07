import numpy as np
from sklearn.metrics import (accuracy_score, 
                             precision_score, 
                             recall_score, 
                             f1_score, 
                             roc_auc_score, 
                             confusion_matrix, 
                             roc_curve, 
                             log_loss
)

def evaluate_classification_metrics(y_true, y_pred, y_prob=None, classes=None, prefix="Test"):
    """
    计算分类模型当中单个数据集的常用分类指标

    Parameters
    ----------
    y_true : array-like
        真实标签
    y_pred : array-like
        预测类别
    y_proba : array-like or None, default=None
        预测概率矩阵，形状 (n_samples, n_classes)；若模型不支持概率可传 None
    classes : array-like or None, default=None
        类别顺序列表，建议传入 clf.classes_ / model.classes_
    prefix : str, default='Test'
        指标键名前缀，如 'Train' / 'Test' / 'Val'

    Returns
    -------
    dict

    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if classes is None:
        classes = np.unique(np.concatenate([y_true, y_pred]))
    else:
        classes = np.array(classes)

    n_classes = len(classes)
    is_binary = n_classes == 2

    m = {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
    }

    if y_prob is not None:
        pos_label = classes[1]
        m[f"{prefix}_log_loss"] = log_loss(y_true, y_prob, labels=classes)
    else:
        m[f"{prefix}_log_loss"] = None

    if is_binary:
        pos_label = classes[1]
        m[f"{prefix}_precision"] = precision_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        )
        m[f"{prefix}_recall"] = recall_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        )
        m[f"{prefix}_f1"] = f1_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        )

        if y_prob is not None:
            try:
                m[f"{prefix}_roc_auc"] = roc_auc_score(
                    (y_true == pos_label).astype(int), y_prob[:, 1]
                )
            except ValueError:
                m[f"{prefix}_roc_auc"] = None
        else:
            m[f"{prefix}_roc_auc"] = None

    else:
        for avg in ["macro", "weighted"]:
            # macro: 计算每个类别的指标的平均值，不考虑类别的不平衡
            # weighted: 计算每个类别的指标的平均值，考虑类别的不平衡(加权平均)
            m[f"{prefix}_precision_{avg}"] = precision_score(
                y_true, y_pred, average=avg, zero_division=0
            )
            m[f"{prefix}_recall_{avg}"] = recall_score(
                y_true, y_pred, average=avg, zero_division=0
            )
            m[f"{prefix}_f1_{avg}"] = f1_score(
                y_true, y_pred, average=avg, zero_division=0
            )
        
        if y_prob is not None:
            try:
                m[f"{prefix}_roc_auc_ovr_macro"] = roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average="macro", labels=classes
                )
            except ValueError:
                m[f"{prefix}_roc_auc_ovr_macro"] = None
        else:
            m[f"{prefix}_roc_auc_ovr_macro"] = None

    return m

def build_classification_metrics(y_train, y_pred_train, y_test, y_pred_test, y_prob_train=None, y_prob_test=None, classes=None):
    """
    汇总训练集和测试集的指标及混沌矩阵
    """

    if classes is None:
        classes = np.unique(np.concatenate([y_train, y_test]))
    else:
        classes = np.array(classes)

    metrics = {}
    metrics.update(
        evaluate_classification_metrics(
            y_train, y_pred_train, y_prob_train, classes=classes, prefix="train"
        )
    )
    metrics.update(
        evaluate_classification_metrics(
            y_test, y_pred_test, y_prob_test, classes=classes, prefix="test"
        )
    )
    metrics["confusion_matrix"] = confusion_matrix(
        y_test, y_pred_test, labels=classes
    ).tolist()

    metrics["accuracy_gap"] = metrics["train_accuracy"] - metrics["test_accuracy"]

    return metrics
    