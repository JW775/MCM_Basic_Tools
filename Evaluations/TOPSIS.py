import numpy as np
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from Normalize.MinMax_Normalization import MinMax_normalization

def TOPSIS(data, weights, indicator_type):
    '''
    利用TOPSIS算法根据指标数据、权重计算综合得分

    :param data: 指标数据 n*m
    :param weights: 权重矩阵 m*1
    :param indicator_type: 指标类型,1为正向指标,0为负向指标 [] n*1
    
    :return: 各样本的综合得分和原始索引（按排名排序） n*2
    '''
    n, m = data.shape
    # MinMax标准化
    Z = MinMax_normalization(data, indicator_type)
    # 计算加权标准化矩阵
    weights = np.array(weights).flatten()
    WZ = Z * weights
    # 计算正理想解和负理想解
    Z_plus = np.max(WZ, axis=0)
    Z_minus = np.min(WZ, axis=0)


    # 计算正负理想解的距离 n*1
    Z_dis_plus = np.sum((WZ - Z_plus) ** 2, axis=1) ** 0.5
    Z_dis_minus = np.sum((WZ - Z_minus) ** 2, axis=1) ** 0.5

    # 计算综合得分 n*1
    Z_score = Z_dis_minus / (Z_dis_plus + Z_dis_minus)
    # 排序
    result = np.array([Z_score, np.arange(n)])
    result = result[:, (-result[0]).argsort()]
    
    return result.T

if __name__ == "__main__":
    # 模拟 5 个对象，4 个指标的数据
    test_data = np.array([
        [85, 90, 78, 92],
        [88, 85, 90, 80],
        [92, 88, 79, 78],
        [80, 92, 82, 90],
        [85, 80, 85, 90]
    ])
    
    # 模拟前面结合 AHP 和 熵权法算出来的综合权重
    test_weights = [0.2, 0.3, 0.1, 0.4]
    
    # 假设 4 个指标全是正向指标
    test_indicator_type = [1, 1, 1, 1]
    
    # 调用 TOPSIS
    results = TOPSIS(test_data, test_weights, test_indicator_type)
    
    # 打印结果
    print("\n--- TOPSIS 评价结果 ---")
    print("原始索引 | 综合得分 | 排名")
    for rank, row in enumerate(results):
        idx = int(row[1])
        score = row[0]
        print(f"对象 {idx:2d}  | {score:.4f} | 第 {rank+1} 名")