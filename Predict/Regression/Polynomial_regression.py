from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

from .Regression_matrics import Regression_matrics

def Polynomial_regression(data, degree=2, max_degree_search=None, use_lasso=False, lasso_alpha=0.01, test_size=0.2, random_state=42, cv=5):
    """
    多项式回归（Pipeline版）—— 直接传入原始 data，内部分割
    
    Parameters
    ----------
    data : 2D numpy array
        原始数据，最后一列为标签 y，其余列为特征 X
    degree : int, default=2
        多项式阶数（当 max_degree_search=None 时生效）
    max_degree_search : int or None, default=None
        如果给值（如3），自动用交叉验证搜索最优 degree（从1到该值）
    use_lasso : bool, default=False
        是否用 Lasso 替代 LinearRegression（自动特征筛选）
    lasso_alpha : float, default=0.01
        Lasso 的正则化强度
    test_size : float, default=0.2
        测试集比例
    random_state : int, default=42
        随机种子
    cv : int, default=5
        交叉验证折数
    
    Returns
    -------
    model : 训练好的 Pipeline
    y_pred : 测试集预测值(1D numpy array)
    metrics : dict, 包含 train/test 的 rmse/mae/r2 + 选中特征信息
    best_degree : int, 最终使用的 degree
    """

    # 划分数据集
    X = data[:, :-1]
    y = data[:, -1]

    # 划分训练集/数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")

    # 确定最优Degree，按照R2评分
    if max_degree_search is not None:
        best_degree = degree
        best_model = None
        best_score = -999

        for d in range(1, max_degree_search + 1):
            model = Pipeline([
                ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                ('scaler', StandardScaler()),
                ('reg', Lasso(alpha=lasso_alpha) if use_lasso else LinearRegression())
            ])

            score = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2')
            mean_score = score.mean()
            std_score = score.std()

            print(f"Degree: {d}, CV R2: {mean_score:.4f} ± {std_score:.4f}")

            if mean_score > best_score:
                best_score = mean_score
                best_degree = d
                best_model = model

        degree = best_degree
        model = best_model
        print(f"Best degree: {best_degree} (cv R2: {best_score:.4f})")

    # 直接指定最佳的Degree
    else:
        # 决定是否使用 L1 正则化
        if use_lasso:
            model = Pipeline([
                ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                ('scaler', StandardScaler()),
                ('reg', Lasso(alpha=lasso_alpha))
            ])
        else:
            model = Pipeline([
                ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                ('scaler', StandardScaler()),
                ('reg', LinearRegression())
            ])

    # 训练模型
    model.fit(X_train, y_train)

    # 预测
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # 评估模型
    rmse_train, r2_train, mae_train = Regression_matrics(y_train, y_pred_train, set_name='Train')
    rmse_test, r2_test, mae_test = Regression_matrics(y_test, y_pred_test, set_name='Test')

    # 检查过拟合
    gap = r2_train - r2_test
    if gap > 0.1:
        print(f"Warning: The model may be overfitting (gap: {gap:.4f}), 可能过拟合")
    elif gap < 0:
        print("Warning: The dataset may be wrong (gap: {gap:.4f}), 可能数据有问题")
    else:
        print(f"Gap: {gap:.4f}, 过拟合检查通过")


    # 如果使用 Lasso, 打印并返回特征筛选结果
    if use_lasso:
        poly = model.named_steps['poly']
        lasso = model.named_steps['reg']
        # [X_0, X_1, X_2, X_1^2, X_2^2, X_1*X_2, ...]
        features_names = poly.get_feature_names_out()

        selected_features = []
        selected_coefs = []

        # lasso.coef_ 是一个数组，包含每个特征的系数
        for name, coef in zip(features_names, lasso.coef_):
            if abs(coef) > 1e-4:    # 过滤掉系数接近0的特征
                print(f"{name}: {coef}")
                selected_features.append(name)
                selected_coefs.append(float(coef))

        print(f"Selected {len(selected_features)} features out of {len(features_names)}")
        print(f"包留了 {len(selected_features)} 个特征, 原始特征数: {len(features_names)}")

        metrics = {
            'train_rmse': rmse_train,
            'train_r2': r2_train,
            'train_mae': mae_train,
            'test_rmse': rmse_test,
            'test_r2': r2_test,
            'test_mae': mae_test,
            'selected_features': selected_features,
            'selected_coefs': selected_coefs,
            'degree': degree
        }

        return model, y_pred_test, metrics, degree


