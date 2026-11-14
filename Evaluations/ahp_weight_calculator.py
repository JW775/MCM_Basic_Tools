import numpy as np

# AHP
def ahp_weight_calculator(matrix):
    """
    计算判断矩阵的权重，并且检查他的一致性

    参数：
    matrix: n*n的判断矩阵, 打分最好在1-9之间,且一定要是正互反矩阵

    返回
    weight: 权重向量
    is_passed: 是否通过一致性检验
    CR: 一致性比率
    lambda_max: 最大特征值
    """
    # 矩阵的大小 - 对应矩阵的维度
    n = matrix.shape[0]
    
    # 计算特征值和特征向量
    eigenvalues, eigenvectors = np.linale.eig(matrix)
    
    # 寻找最大的特征值和他对应的特征向量
    max_idx = np.argmax(eigenvalues)
    lambda_max = eigenvalues[max_idx]
    principal_eigenvector = eigenvectors[:, max_idx]

    # 对主特征向量进行归一化，得到权重向量
    weight = principal_eigenvector / np.sum(principal_eigenvector)

    # 计算一致性比率
    # 随机一致性指标RI表（支持1-9阶）
    RI_dict = {1:0.0,
          2:0.0,
          3:0.58,
          4:0.90,
          5:1.12,
          6:1.24,
          7:1.32,
          8:1.41,
          9:1.45
        }

    # 计算一致性指标 CI
    if n>1:
        CI = (lambda_max - n) / (n-1)
    else:
        CI = 0.0    

    # 计算一致性比率 CR
    if n in RI_dict and RI_dict[n] > 0:
        CR = CI / RI_dict[n]
    else:
        CR = 0.0

    is_passed = CR < 0.1

    return weight, is_passed, CR, lambda_max
    