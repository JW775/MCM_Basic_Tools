import numpy as np

def Z_score_Normalization(data, indicator_type=None):
    """
    Z-score 正则化, 此方法只处理缩放,如果需要根据业务进行方向处理,要额外处理

    :param data: 2D array, 每行代表一个样本, 每列代表一个特征
    
    :return: 2D array, 正则化后的数据
    """ 

    data = np.asarray(data, dtype=np.float32)
    mu = np.mean(data, axis=0)
    sigma = np.std(data, axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma) # 防止除以0, 将0 替换为1.0
    
    return (data - mu) / sigma


 