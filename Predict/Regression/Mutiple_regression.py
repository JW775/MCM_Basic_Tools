from sklearn.linear_model import LinearRegression, Lasso, LassoCV, Ridge, RidgeCV, ElasticNet, ElasticNetCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
import numpy as np

from .Regression_matrics import Regression_matrics

# 
def multiple_regression(data, degree=2, 
                        use_polynomial_features=True, max_degree_search=None, use_degree_search=False,
                        use_lasso=False, lasso_alpha=None, 
                        use_ridge=False, ridge_alpha=None,
                        l1_ratio=None, alphas=None, select_params=False, elastic_alpha=None,
                        test_size=0.2, random_state=42, cv=5, max_iter=20000):
    """
    此代码包含了普通的线性回归, 多项式回归, Lasso, Ridge等回归模型的实现, 通过控制参数可以实现不同的回归模型
    - 使用普通的线性回归则 (无多项式), 传入参数 use_polynomial_features=False, degree=1
    - 使用多项式回归，需要自动选择最优的 degree, 传入参数 use_polynomial_features=True, max_degree_search=5 (默认值), 不使用则直接传入指定的 degree, use_degree_search=False
    - 使用 Lasso 回归，需要传入参数 use_lasso=True, lasso_alpha=[0.0001, 0.001, 0.01, 0.1, 1](默认值), 如果传入单个 float 值则直接使用该值, 如果传入 list 则使用交叉验证选择最优 alpha
    - 使用 Ridge 回归，需要传入参数 use_ridge=True, ridge_alpha=[0.0001, 0.001, 0.01, 0.1, 1](默认值), 如果传入单个 float 值则直接使用该值, 如果传入 list 则使用交叉验证选择最优 alpha
    - **使用 弹性网络 (Elastic Net)即同时使用 Lasso 和 Ridge, 传入参数 use_lasso=True, use_ridge=True, alphas=np.logspace(-4, 2, 50), l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], 如果需要指定参数则select_param=False, elastic_alpha和l1_ratio再传入指定的单个参数(一定需要), 如果需要自动选择参数则select_param=True, 强制使用默认的参数

    !!! 注意：调用此函数的时候, 记得严格按照参数说明传入, 不然容易报错, 此代码的健壮性不是很强
    
    Parameters
    ----------
    data : 2D numpy array
        原始数据，最后一列为标签 y, 其余列为特征 X
    degree : int, default=2
        多项式阶数（当 max_degree_search=None 时生效）
    use_polynomial_features : bool, default=True
        是否使用多项式特征
    max_degree_search : int or None, default=None
        用于用交叉验证搜索最优 degree(从1到该值)，并返回最优 degree
    use_degree_search : bool, default=False
        是否使用 degree 搜索
    use_lasso : bool, default=False
        是否用 Lasso 替代 LinearRegression(自动特征筛选)
    lasso_alpha : list or float, default=[0.0001, 0.001, 0.01, 0.1, 1]
        如果传 list, 用于用交叉验证选最优 alpha
        如果传 float, 直接用该值
    use_ridge : bool, default=False
        是否用 Ridge 替代 LinearRegression
    ridge_alpha : list or float, default=[0.0001, 0.001, 0.01, 0.1, 1]
        Ridge 的正则化强度
    l1_ratio : list or float, default=None
        弹性网络中 L1 的占比
    alphas : list or float, default=None
        弹性网络中正则化强度的候选值
    select_params : bool, default=False
        弹性网络是否使用交叉验证选择最优参数
    elastic_alpha: float, default=None
        弹性网络中的正则化强度
        在使用弹性网络时, 如果不使用交叉验证选择最优参数, 则需要手动传入该参数
    test_size : float, default=0.2
        测试集比例
    random_state : int, default=42
        随机种子
    cv : int, default=5
        交叉验证折数
    max_iter : int, default=20000
        最大迭代次数
    
    
    
    
    Returns
    -------
    model : 训练好的 Pipeline
    y_pred_test : 测试集预测值(1D numpy array)
    y_pred_train : 训练集预测值(1D numpy array)
    metrics : dict, 
    degree : int, 最终使用的 degree
    """
    

    # 划分数据集
    X = data[:, :-1]
    y = data[:, -1]

    # 划分训练集/数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    

    # 判断传入的alpha决定是否使用交叉验证选择最优alpha
    if use_lasso and not use_ridge and lasso_alpha is None:
        lasso_alpha = [0.0001, 0.001, 0.01, 0.1, 1]

    # 判断是 list 还是单个值
    if isinstance(lasso_alpha, (int, float)):
        lasso_alpha = [lasso_alpha]
        auto_select_lasso_alpha = False
    else:
        lasso_alpha = lasso_alpha
        auto_select_lasso_alpha = True



    # 判断传入的alpha决定是否使用交叉验证选择最优alpha
    if use_ridge and not use_lasso and ridge_alpha is None:
        ridge_alpha = [0.0001, 0.001, 0.01, 0.1, 1]
    if isinstance(ridge_alpha, (int, float)):
        ridge_alpha = [ridge_alpha]
        auto_select_ridge_alpha = False
    else:
        ridge_alpha = ridge_alpha
        auto_select_ridge_alpha = True

    # 判断是否同时使用 Lasso 和 Ridge (使用弹性网络)
    if use_lasso and use_ridge:
        if select_params:
            # L1 的占比
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9]
            # 生成 50 个 alpha 值，从 \(10^{-4}\) 到 \(10^{2}\)，在对数尺度上均匀分布
            alphas = np.logspace(-4, 2, 50)

        else:
            if elastic_alpha is None:
                raise ValueError("手动模式下必须指定 elastic_alpha")

            if not isinstance(elastic_alpha, (int, float)):
                raise ValueError("elastic_alpha 必须是单个数值")

            if l1_ratio is None or not isinstance(l1_ratio, (int, float)):
                raise ValueError("手动模式下 l1_ratio 必须是单个数值")

            if not 0 <= l1_ratio <= 1:
                raise ValueError("l1_ratio 必须在 0 到 1 之间")
            

    # 根据传入的参数，选择需要用到的模型类型
    # 先选择普通的线性模型和多项式模型
    if use_polynomial_features:
        # 选择是否使用 degree 自动搜索
        if use_degree_search:
            if max_degree_search is None:
                max_degree_search = 5
            else:
                max_degree_search = max_degree_search

            # 确定最优的Degree, 按照R2评分
            best_degree = degree
            best_model = None
            best_score = -np.inf

            for d in range(1, max_degree_search + 1):
                # ---选择正则化---
                # 只使用 Lasso
                if use_lasso and not use_ridge:
                    # ---判断是否使用cv找最佳参数---
                    if auto_select_lasso_alpha:
                        model = Pipeline([
                            ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                            ('scaler', StandardScaler()),
                            ('reg', LassoCV(alphas=lasso_alpha, cv=cv, max_iter=max_iter, random_state=random_state))
                        ])
                    # ---直接使用参数---
                    else:
                        model = Pipeline([
                            ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                            ('scaler', StandardScaler()),
                            ('reg', Lasso(alpha=lasso_alpha[0], max_iter=max_iter, random_state=random_state))
                        ])

                

                # 只使用 Ridge
                elif use_ridge and not use_lasso:
                    # ---判断是否使用cv找最佳参数---
                    if auto_select_ridge_alpha:
                        model = Pipeline([
                            ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                            ('scaler', StandardScaler()),
                            ('reg', RidgeCV(alphas=ridge_alpha, cv=cv))
                        ])
                    # ---直接使用参数---
                    else:
                        model = Pipeline([
                            ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                            ('scaler', StandardScaler()),
                            ('reg', Ridge(alpha=ridge_alpha[0]))
                        ])

                # 同时使用 Lasso 和 Ridge
                elif use_lasso and use_ridge:
                    # ---判断是否使用cv找最佳参数---
                    if select_params:
                        model = Pipeline([
                            ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                            ('scaler', StandardScaler()),
                            ('reg', ElasticNetCV(l1_ratio=l1_ratio, alphas=alphas, cv=cv, max_iter=max_iter, random_state=random_state))
                        ])
                    # ---直接使用参数---
                    else:
                        model = Pipeline([
                            ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                            ('scaler', StandardScaler()),
                            ('reg', ElasticNet(l1_ratio=l1_ratio, alpha=elastic_alpha, max_iter=max_iter, random_state=random_state))
                        ])

                # 不使用正则化
                else:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', LinearRegression())
                    ])

                score = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2', random_state=random_state)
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
        
        
        
        
        # 无需自动选择Degree
        else:
            degree = degree
            if use_lasso and not use_ridge:
                # ---判断是否使用cv找最佳参数---
                if auto_select_lasso_alpha:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', LassoCV(alphas=lasso_alpha, cv=cv, max_iter=max_iter, random_state=random_state))
                    ])
                # ---直接使用参数---
                else:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', Lasso(alpha=lasso_alpha[0] if isinstance(lasso_alpha, list) else lasso_alpha, max_iter=max_iter, random_state=random_state))
                    ])
    
            # 只使用 Ridge
            elif use_ridge and not use_lasso:
                # ---判断是否使用cv找最佳参数---
                if auto_select_ridge_alpha:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', RidgeCV(alphas=ridge_alpha, cv=cv))
                    ])
                # ---直接使用参数---
                else:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', Ridge(alpha=ridge_alpha[0] if isinstance(ridge_alpha, list) else ridge_alpha))
                    ])
    
            # 同时使用 Lasso 和 Ridge
            elif use_lasso and use_ridge:
                # ---判断是否使用cv找最佳参数---
                if select_params:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', ElasticNetCV(l1_ratio=l1_ratio, alphas=alphas, cv=cv, max_iter=max_iter, random_state=random_state))
                    ])
                # ---直接使用参数---
                else:
                    model = Pipeline([
                        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                        ('scaler', StandardScaler()),
                        ('reg', ElasticNet(l1_ratio=l1_ratio, alpha=elastic_alpha, max_iter=max_iter, random_state=random_state))
                    ])
    
            # 不使用正则化
            else:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', LinearRegression())
                ])



    
    # 使用线性模型    
    else:
        degree = 1
        # 只使用Lasso
        if use_lasso and not use_ridge:
            # ---判断是否使用cv找最佳参数---
            if auto_select_lasso_alpha:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', LassoCV(alphas=lasso_alpha, cv=cv, max_iter=max_iter, random_state=random_state))
                ])
            # ---直接使用参数---
            else:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', Lasso(alpha=lasso_alpha[0] if isinstance(lasso_alpha, list) else lasso_alpha, max_iter=max_iter, random_state=random_state))
                ])

        # 只使用 Ridge
        elif use_ridge and not use_lasso:
            # ---判断是否使用cv找最佳参数---
            if auto_select_ridge_alpha:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', RidgeCV(alphas=ridge_alpha, cv=cv))
                ])
            # ---直接使用参数---
            else:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', Ridge(alpha=ridge_alpha[0] if isinstance(ridge_alpha, list) else ridge_alpha))
                ])

        # 同时使用 Lasso 和 Ridge, 即使用弹性网络
        elif use_lasso and use_ridge:
            # ---判断是否使用cv找最佳参数---
            if select_params:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', ElasticNetCV(l1_ratio=l1_ratio, alphas=alphas, cv=cv, max_iter=max_iter, random_state=random_state))
                ])
            # ---直接使用参数---
            else:
                model = Pipeline([
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('scaler', StandardScaler()),
                    ('reg', ElasticNet(l1_ratio=l1_ratio, alpha=elastic_alpha, max_iter=max_iter, random_state=random_state))
                ])

        # 不使用正则化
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

    

    

    # 多项式展开之后的特征数量
    if 'poly' in model.named_steps:
        poly = model.named_steps['poly']
        n_features = poly.n_output_features_
    else:
        n_features = X_train.shape[1]

    train_metrics = Regression_matrics(
        y_train, y_pred_train,
        set_name='Train',
        n_features=n_features
    )

    test_metrics = Regression_matrics(
        y_test, y_pred_test,    
        set_name='Test',
        n_features=n_features
    )

    # Lasso / ElasticNet 特征筛选
    selected_features = []
    selected_coefs = []

    if use_lasso:
        poly = model.named_steps['poly']
        reg = model.named_steps['reg']

        # 获取特征名称
        feature_names = poly.get_feature_names_out()

        print('\nSelected Features: ')
        for name, coef in zip(feature_names, reg.coef_):
            if abs(coef) > 1e-4:
                print(f'{name}: {coef:.6f}')
                selected_features.append(name)
                selected_coefs.append(float(coef))

        print(
            f"Selected {len(selected_features)} features out of {len(feature_names)} features"
        )

    # 获取模型参数
    reg = model.named_steps['reg']

    best_alpha = getattr(reg, 'alpha_', None)
    if best_alpha is None:
        best_alpha = getattr(reg, 'alpha', None)

    best_l1_ratio = getattr(reg, 'l1_ratio_', None)
    if best_l1_ratio is None:
        best_l1_ratio = getattr(reg, 'l1_ratio', None)

    # 计算训练集和测试集的R2差距
    r2_gap = train_metrics['r2'] - test_metrics['r2']

    if r2_gap > 0.1:
        print(f"Warning: The model may be overfitting (R2 gap: {r2_gap:.4f}), 可能过拟合")
    elif r2_gap < -0.1:
        print(f"Warning: The Test R2 is higher than Train R2 (R2 gap: {r2_gap:.4f}), 可能测试集相对比较容易预测")
    else:
        print(f"R2 gap: {r2_gap:.4f}, The train and test R2 are close")

    # 构建结果字典
    metrics = {
        'model_type': type(reg).__name__,
        'degree': degree,

        'train': train_metrics,
        'test': test_metrics,

        'best_alpha': best_alpha,
        'best_l1_ratio': best_l1_ratio,

        'r2_gap': r2_gap,

        'selected_features': selected_features,
        'selected_coefs': selected_coefs
    }

    print("!!!注意: 该函数返回的权重值对应的是经过Z-score标准化之后的权重值")

    return model, y_pred_test, y_pred_train, metrics, degree
        


