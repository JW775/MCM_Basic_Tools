from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np


def Regression_matrics(y_true, y_pred, set_name='Test'):
    """
    计算回归模型的评估指标， 包含 RMSE, R2, MAE
    
    :param y_true: 真实值 - size:(n_samples, 1) 二维数组， 直接从前面的2D数组中取出最后一列即可
    :param y_pred: 预测值 - size:(n_samples,) 一维数组
    :param set_name: 数据集名称，用于打印输出
    
    :return: RMSE, R2, MAE
    """
    # 先将y_pred转换为一维数组
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    print(f'{set_name} RMSE: {rmse:.4f}')
    print(f'{set_name} R2: {r2:.4f}')
    print(f'{set_name} MAE: {mae:.4f}')

    return rmse, r2, mae