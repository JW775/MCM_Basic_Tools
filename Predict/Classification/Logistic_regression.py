from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from collections import Counter
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, 
                             precision_score, 
                             recall_score, 
                             f1_score, 
                             log_loss, 
                             roc_auc_score, 
                             confusion_matrix)
import numpy as np
import pandas as pd

from Predict.Classification.classification_matrics import evaluate_classification_metrics, build_classification_metrics


def logistic_regression(data,
                        penalty='l2', #可选 'l1' 或 'l2' 或 'elasticent' 或 None
                        C=1.0, # 正则化强度的倒数，默认为1.0, 越小越强
                        l1_ratio=None, # 仅在 penalty='elasticent' 时有效
                        class_weight=None, # 可选 None 或 'balanced' 
                        threshold=0.5, # 二分类自定义阈值
                        solver='None', # 可选 'newton-cg' 或 'lbfgs' 或 'liblinear' 或 'sag' 或 'saga', None则自动匹配
                        test_size=0.2, # 测试集比例
                        random_state=42,
                        cv=5,
                        max_iter=10000,
                        feature_names=None,
                        verbose=True
                        ):

    """
    逻辑回归分类器
    不强制二分类的标签必须是0和1, 多分类也不强制, 但都建议提前转换为整数标签

    params:
    data: 2D numpu array
        原始数据, 最后一列是标签y, 其余列是特征X, 注意不要尽情标准化预处理
    penalty: str, dafault='l2'
        正则化类型, 注意拼写一定要正确,否则结果容易不准确
    C: float, default=1.0
        正则化强度的倒数, 默认为1.0, 越小越强
    l1_ratio: float, default=None
        仅在 penalty='elasticent' 时有效, L1占比 (0~1)
    class_weight: dict, default=None
        可选 None 或 'balanced'  或手动传{0:1, 1:10}
    threshold: float, default=0.5
        二分类自定义阈值
    solver: str, default=None
        优化算法, None则根据penalty自动匹配
    test_size: float, default=0.2
        测试集比例
    random_state: int, default=42
        随机种子
    cv: int, default=5
        交叉验证折数
    max_iter: int, default=10000
        最大迭代次数
    feature_names: list, default=None
        特征名, None则自动生成
    verbose: bool, default=True
        是否打印信息

    return:
    model: 训练好的Pipeline, 可以直接使用
    y_pred_test: 测试集预测类别
    y_pred_train: 训练集预测类别
    y_pred_proba_test: 测试集预测概率
    y_pred_proba_train: 训练集预测概率
    metrics: 包含各项评估指标
    
    """

    # 划分数据集
    X = data[:, :-1]
    y = data[:,-1].astype(int)

    
   
    n_classes = len(np.unique(y))
    n_features = X.shape[1]
    is_binary = n_classes == 2
    is_multiclass = n_classes > 2
    if is_multiclass:
        print("Multiclass classification")
        print("这是一个多分类问题")
    if is_binary:
        print("Binary classification")
        print("这是一个二分类问题")

    # 检查penalty
    valid_penaltied = ['l1', 'l2', 'elasticnet', None]
    if penalty not in valid_penaltied:
        raise ValueError(f"Invalid penalty: {penalty}. Valid penalties: {valid_penaltied}")

    # 如果使用弹性网络,设定l1_ratio
    if penalty == 'elasticnet':
        effective_l1_ratio = 0.5 if l1_ratio is None else l1_ratio
        if not (0.0 <= effective_l1_ratio <= 1.0):
            raise ValueError(f"Invalid l1_ratio: {l1_ratio}. Must be between 0 and 1")
    
    # 生成特征名序列,方便后续使用和观察
    if feature_names is None:
        feature_cols = [f"f_{i}" for i in range(n_features)]
    else:
        if len(feature_names) != n_features:
            raise ValueError(f"Invalid feature_names: {feature_names}. Must be the same length as X")
        feature_cols = feature_names

    # 判断是否分层抽取测试集和训练集, 保护性
    min_class_count = min(Counter(y).values())
    stratify = y if min_class_count > 1 else None
    if stratify is None and verbose:
        print("Warning: Stratification is not possible due to class imbalance. Using random sampling instead.")
        print("最小样本类别 < 2, 无法分层采样, 使用随机抽样")

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                            test_size=test_size, 
                                                            random_state=random_state, 
                                                            stratify=stratify)
    except ValueError as e:
        if verbose:
            print("⚠️  分层切分未成功（样本数或测试集比例过小），已降级为普通随机切分")
        X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                            test_size=test_size,
                                                            random_state=random_state,
                                                            stratify=None
                                                            )
    if verbose:
        print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        print(f"Classes: {np.unique(y_train)}")
    
    # solver的自动匹配
    if solver is None:
        if penalty == 'l1':
            solver = 'saga' if is_multiclass else 'liblinear'
        elif penalty == 'elasticnet':
            solver = 'saga'
        else:
            solver = 'lbfgs'


    # 构建模型
    lr_params = dict(
        penalty=penalty,
        C=C,
        solver=solver,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
    )
    if penalty == 'elasticnet':
        lr_params['l1_ratio'] = effective_l1_ratio

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(**lr_params))
    ])

    # 拟合训练
    model.fit(X_train, y_train)

    # 预测
    clf = model.named_steps['clf']
    scaler = model.named_steps['scaler']

    # 输出预测概率
    y_proba_test = model.predict_proba(X_test)
    y_proba_train = model.predict_proba(X_train)

    # 如果是二元分类, 根据阈值预测分类, model.predict()阈值固定是0.5
    if is_binary:
        # clf.classes_是一个numpy数组,按照升序排好了y的标签类型
        # predict_proba返回的列和classes_的列是对应的
        pos_label = clf.classes_[1]
        neg_label = clf.classes_[0]
        y_pred_train = np.where(y_proba_train[:,1] >= threshold, pos_label, neg_label)
        y_pred_test = np.where(y_proba_test[:,1] >= threshold, pos_label, neg_label)
    # 多分类则按照softmax
    else:
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

    metrics = build_classification_metrics(y_train, y_pred_train, y_test, y_pred_test, y_prob_train=y_proba_train, y_prob_test=y_proba_test, classes=clf.classes_)

    # 打印出表
    # 防止极少数特征方差为0, 导致scaler.scale_中有0
    safe_scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)

    if is_binary:
        std_coefs = clf.coef_[0]
        raw_coefs = std_coefs / safe_scale
        coef_df = pd.DataFrame(
            {
                "feature": feature_cols,
                "std_coef": std_coefs, # 标准化系数, 特征标准化之后, 每增加一个标准差,对数几率的变化率, 适合横向对比哪个
                "abs_std_coef": np.abs(std_coefs), # 绝对值
                "odds_ratio_std": np.exp(std_coefs), # 每增加 1 个标准差，发生正类的几率变为原来的多少倍”（OR > 1 提高几率，OR < 1 降低几率，OR = 1 无影响）。
                "raw_coef": raw_coefs, # 还原到原始特征单位的系数。代表原始特征每增加 1 个实际单位（比如年龄加 1 岁、收入加 1 万元）时，对数几率的变化量
                "odds_ratio_raw": np.exp(raw_coefs), # 原始特征每增加 1 个实际单位 对应的优势比。
                "direction": ["positive" if c > 0 else "negative" for c in std_coefs], # 正向还是负向影响
            }
        ).sort_values("abs_std_coef", ascending=False).reset_index(drop=True) # 把影响力最大的特征放在前面
    else:
        coef_df = pd.DataFrame(
            clf.coef_,
            index=[f"class_{c}" for c in clf.classes_],
            columns=feature_cols,
        )

    metrics["coef_table"] = coef_df

    # 过拟合检查和输出
    acc_gap = metrics['accuracy_gap']
    metrics["accuracy_gap"] = acc_gap

    if verbose:
        if acc_gap > 0.1:
            print(f"⚠️  Warning: 可能过拟合 (Accuracy gap: {acc_gap:.4f})")
        else:
            print(f"Accuracy gap: {acc_gap:.4f}")

        print("\n=== Test Metrics ===")
        for k, v in metrics.items():
            if k not in {"coef_table", "confusion_matrix"}:
                print(f"  {k}: {v}")

    return model, y_pred_test, y_pred_train, y_proba_test, metrics



    
   