import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

def gm_1_1(
        series,
        steps=3,
        auto_background=False,
        optimize_initial=False,
        alpha_grid=None,
        initial_search_scale=0.3,
        verbose=True
):
    """
    params:
        series: 1D array-like
            需要预测的时间序列, 默认一维
        steps: int, default 3
            预测的步数
        auto_background: bool, default False
            是否自动计算背景值(原始方法默认为0.5)
        auto_initial: bool, default False
            是否计算初始值(原始方法默认以series[0]作为初始值)
        alpha_grid: 1D array-like, default None
            背景值的取值范围
        initial_search_scale: float, default 0.3
            初始值搜索的范围
        verbose: bool, default True
            是否打印信息

    return:
        
        model_info: dict
            模型参数与序列信息字典，包含以下键值：
            - 'a' (float): 发展系数，决定时间响应曲线的增长/衰减速度与方向
            - 'b' (float): 灰作用量，反映系统受外部/隐含因素驱动的强度
            - 'alpha' (float): 实际使用的背景值权重（默认固定为 0.5；若 auto_background=True 则为网格搜索最优值）
            - 'x0_raw' (float): 训练序列原始首项 x^(0)(1)
            - 'x0_init' (float): 实际用于时间响应还原的初始项（默认等于 x0_raw；若 optimize_initial=True 则为优化后的值）
        y_pred_train: np.ndarray
            训练期还原拟合序列，一维浮点数组，形状为 (n,)，与输入序列长度一致
        y_pred_forecast: np.ndarray
            未来预测序列，一维浮点数组，形状为 (steps,)，对应第 n+1 到第 n+steps 期
        metrics: dict
            评估指标与明细表字典，包含以下键值：
            - 'mae' (float): 训练期平均绝对误差（Mean Absolute Error），与原始序列同量纲，越小越好
            - 'rmse' (float): 训练期均方根误差（Root Mean Squared Error），与原始序列同量纲，对大误差更敏感，越小越好
            - 'mape' (float): 训练期平均绝对百分比误差（Mean Absolute Percentage Error），单位为 %（已乘 100.0），越小越好
            - 'posterior_c' (float): 后验差比值 C（残差标准差 / 原始序列标准差），越小越好（若序列标准差为 0 则为 np.nan）
            - 'small_error_prob_p' (float): 小误差概率 P，衡量残差落在阈值内样本的比例，越大越好（越接近 1 越好）
            - 'result_table' (pd.DataFrame): 合并后的训练与预测明细表，共 n + steps 行，包含列：
                ['period', 'stage', 'actual', 'pred', 'residual', 'abs_pct_error_%']
    """

    X0 = np.asarray(series, dtype=float).ravel()
    n = X0.size

    # 异常检测
    if n < 4:
        raise ValueError("The length of the series must be greater than 3. GM(1,1)至少需要四个样本")
    if steps < 1:
        raise ValueError("The number of steps must be greater than 0")
    if np.any(X0 <= 0):
        raise ValueError("The series must be positive")
    if initial_search_scale <= 0 or initial_search_scale >= 1:
        raise ValueError("The initial_search_scale must be between 0 and 1")

    if alpha_grid is None:
        alpha_candidates = np.linspace(0.05, 0.95, 19)
    else:
        alpha_candidates = np.asarray(alpha_grid, dtype=float).ravel()

    # 计算参数a,b
    def _fit_ab(data_1d, alpha_val):
        # 累加构建X1序列
        X1 = np.cumsum(data_1d)
        Z1 = alpha_val * X1[1:] + (1 - alpha_val) * X1[:-1]
        B = np.column_stack((-Z1, np.ones_like(Z1)))
        # 最小二乘法求解
        params, _, _, _ = np.linalg.lstsq(B, data_1d[1:], rcond=None)
        return float(params[0]), float(params[1])

    def _simulate_x0(a_val, b_val, init_val, total_len):
        k = np.arange(total_len, dtype=float)
        if abs(a_val) < 1e-12:
            x1_hat = init_val + b_val * k
        else:
            u_val = b_val / a_val
            x1_hat = (init_val - u_val) * np.exp(-a_val * k) + u_val

        x0_hat = np.empty(total_len, dtype=float)
        x0_hat[0] = x1_hat[0]
        x0_hat[1:] = np.diff(x1_hat)

        # 出来的x0_hat的长度刚好满足
        return x0_hat 
    

    X0_raw = float(X0[0])

    # 1. 背景值权重(默认关闭, 固定 0.5)
    if auto_background:
        # 计算最优的alpha值
        best_alpha, best_mape = 0.5, np.inf
        for cand_alpha in alpha_candidates:
            a_c, b_c = _fit_ab(X0, float(cand_alpha))
            pred_c = _simulate_x0(a_c, b_c, X0_raw, n)
            mape_c = np.mean(np.abs((X0 - pred_c) / X0) * 100.0)
            if mape_c < best_mape:
                best_alpha = float(cand_alpha)
                best_mape = float(mape_c)

        alpha = best_alpha
    else:
        alpha = 0.5

    # 2. 估计发展系数a和 灰作用度b
    a, b = _fit_ab(X0, alpha)

    # 3. 初始值优化
    if optimize_initial:
        low = max(1e-8, X0_raw * (1 - initial_search_scale))
        high = max(low * 1.01, X0_raw * (1 + initial_search_scale))

        # 计算相对误差平方的均值, 目标函数
        def _obj(init_cand):
            pred_c = _simulate_x0(a, b, float(init_cand), n)

            return float(np.mean(((X0 - pred_c) / X0) ** 2))

        # 在闭区间内找到能使_obj最小的初始值
        res = minimize_scalar(_obj, bounds=(low, high), method='bounded')
        # 可以收敛就使用, 否则使用原始值
        X0_init = float(res.x) if res.success else X0_raw
    else:
        X0_init = X0_raw

    # 4. 拟合并预测
    full_pred = _simulate_x0(a, b, X0_init, n+steps)
    # 训练集预测值
    y_pred_train = full_pred[:n]
    # 直接预测的未来值
    y_pred_forecast = full_pred[n:]

    # 计算残差和误差
    residuals = X0 - y_pred_train # 残差
    abs_err = np.abs(residuals) # 绝对误差
    rel_err = abs_err / X0 # 相对误差

    # 后验差检验, c是残差标准差和原始标准差的比值(越小越好), 
    s1 = float(np.std(X0, ddof=1))
    s2 = float(np.std(residuals, ddof=1))
    c_ratio = float(s2 / s1) if s1 > 0 else np.nan
    # 小概率误差P, 概率p=0.6745, 残差小于p*s1的样本占比(越小越好)
    p_prob = float(np.mean(abs_err < 0.6745 * s1)) if s1 > 0 else np.nan

    result_df = pd.DataFrame({
        "period": np.arange(1, n + steps + 1),
        "stage": ["train"] * n + ["forecast"] * steps,
        "actual": np.concatenate([X0, np.full(steps, np.nan)]),
        "pred": full_pred,
        "residual": np.concatenate([residuals, np.full(steps, np.nan)]),
        "abs_pct_error_%": np.concatenate([rel_err * 100.0, np.full(steps, np.nan)]),
    })

    metrics = {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "mape": float(np.mean(rel_err) * 100.0),
        "posterior_c": c_ratio,
        "small_error_prob_p": p_prob,
        "result_table": result_df,
    }

    model_info = {
        "a": a,
        "b": b,
        "alpha": alpha,
        "x0_raw": X0_raw,
        "x0_init": X0_init,
    }

    if verbose:
        print(f"a={a:.6f}, b={b:.6f}, alpha={alpha:.4f}, x0_init={X0_init:.6f}")
        print(f"MAPE={metrics['mape']:.2f}%, RMSE={metrics['rmse']:.4f}, C={c_ratio:.4f}, P={p_prob:.4f}")
        print("Forecast:", np.round(y_pred_forecast, 4))

    return model_info, y_pred_train, y_pred_forecast, metrics
