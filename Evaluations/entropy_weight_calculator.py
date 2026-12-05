import numpy as np
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from Normalize.MinMax_Normalization import MinMax_normalization

def entropy_weight_calculator(matrix, indicator_type):
    '''
    计算熵权分析法得到的权重矩阵以及各个样本的得分

    :param matrix: 评价矩阵，每一行代表一个样本，每一列代表一个指标
    :param indicator_type: 指标类型,1表示正向指标,0表示负向指标
    :return: 权重矩阵，样本得分
    '''
    n, m = matrix.shape

    Z = MinMax_normalization(matrix, indicator_type)

    sum_Z = Z.sum(axis=0)
    P = Z / sum_Z

    K = 1.0 / np.log(n)

    P_ln_P = np.where(P > 0, P * np.log(P), 0)
    H = -K * P_ln_P.sum(axis = 0)

    D = 1 - H

    W = D / D.sum()

    S = matrix @ W

    return W, S

if __name__ == "__main__":
    # 假设有 5 个餐厅，4 个指标的数据
    test_data = np.array([
        [85, 90, 78, 92],
        [88, 85, 90, 80],
        [92, 88, 79, 78],
        [80, 92, 82, 90],
        [85, 80, 85, 90]
    ])
    weight, scores = entropy_weight_calculator(test_data, [1,1,1,1])
    print("指标权重:", weight)
    print("综合得分:", scores)
    print(weight.shape, scores.shape)
    