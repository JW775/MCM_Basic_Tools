import numpy as np

def MinMax_normalization(data, indicator_type):
    """
    使用 Min-Max 归一化方法对数据进行归一化处理
    :param data: 待归一化的数据, m * n 的二维数组
    :param indicator_type: 指标类型序列, 1表示此列为正向指标, 0则表示反向指标
    :return: 归一化后的数据
    """
    m, n = data.shape
    norm_data = np.zeros((m,n))

    for j in range(n):
        col = data[:,j]
        min_val = np.min(col)
        max_val = np.max(col)

        if min_val == max_val:
            norm_data[:,j] = 0.5

        if indicator_type[j] == 1:
            norm_data[:,j] = (col - min_val) / (max_val - min_val)
        else:
            norm_data[:,j] = (max_val - col) / (max_val - min_val)

    return norm_data
    