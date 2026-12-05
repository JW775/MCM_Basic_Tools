from sklearn.linear_model import LinearRegression
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
import sys



from Normalize.Z_score_Normalization import Z_score_Normalization
from .Regression_matrics import Regression_matrics

def Linear_regression_base(data, indicator_type=None, bias=True):
    '''
    基于线性回归的预测模型(基础版),使用Z-score标准化, 如果需要划分训练集和测试集,请在调用此函数前自行划分数据集, 此函数不进行划分
    打印评估系数RMSE, R2, MAE
    判断指标的时候建议提前划分训练集和测试集, 否则可能会出现过拟合的情况

    :param data: 输入数据 (未归一化的2Dnumpy数组), 每行代表一个样本, 每列代表一个特征, 最后一列默认是标签，其余列是特征，且未加偏置项
    :param bias: 是否添加偏置项, 默认为True, 如果为False, 则不添加偏置项
    :param indicator_type: 指标类型
    :return: 模型预测结果
    '''
    # 划分数据
    X = data[:, :-1]
    y = data[:, -1]
    
    # 数据归一化
    normalized_X = Z_score_Normalization(X)

    
    

    

    # 模型训练
    # 决定是否加偏置项
    model = LinearRegression(fit_intercept=bias)
    model.fit(normalized_X, y)

    # 模型预测
    y_pred = model.predict(normalized_X)

    # 计算评估指标
    rmse, r2, mae = Regression_matrics(y, y_pred, set_name='Train')


    return y_pred
