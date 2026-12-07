from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np


def Regression_matrics(y_true, y_pred, set_name='Test', n_features=None):
    """
    计算回归模型的评估指标， 包含 RMSE, R2, MAE, MSE, adjusted R²
    返回字典, 如果后续需要, 调用的时候用使用的键是全部小写形式

    
    :param y_true: 真实值 - size:(n_samples, 1) 二维数组， 直接从前面的2D数组中取出最后一列即可
    :param y_pred: 预测值 - size:(n_samples,) 一维数组
    :param set_name: 数据集名称，用于打印输出
    :param n_features: 特征数, 用于计算调整后的R²
    
    :return: RMSE, R2, MAE
    """
    # 先将y_pred转换为一维数组
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    n = len(y_true)
    # 调整 R²：只有样本数大于特征数 + 1 时才计算
    n = len(y_true)
    if n_features is not None and n > n_features + 1:
        adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    else:
        adjusted_r2 = None

    metrics = {
        'rmse': float(rmse),
        'r2': float(r2),
        'mae': float(mae),
        'mse': float(mse),
        'adjusted_r2': (float(adjusted_r2) if adjusted_r2 is not None else None)
    }

    print(f'\n{set_name} Evaluation:')
    print(f'{set_name} MSE:  {mse:.4f}')
    print(f'{set_name} RMSE: {rmse:.4f}')
    print(f'{set_name} MAE:  {mae:.4f}')
    print(f'{set_name} R2:   {r2:.4f}')
    if adjusted_r2 is not None:
        print(f'{set_name} Adjusted R2: {adjusted_r2:.4f}')
    else:
        print(f'{set_name} Adjusted R2: Not available')

    return metrics

    