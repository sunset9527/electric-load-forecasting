"""
数据预处理工具模块
提供CSV数据读取、时间格式化、排序去重等基础数据处理功能
"""
import pandas as pd
import numpy as np


def data_preprocessing(file_path, logger=None):
    """
    数据预处理：读取CSV、时间格式化、排序、去重

    Parameters:
    -----------
    file_path : str
        CSV文件路径
    logger : Logger, optional
        日志记录器，若不提供则使用print

    Returns:
    --------
    pandas.DataFrame
        处理后的数据，包含'time'和'power_load'两列

    Notes:
    ------
    处理步骤：
    1. 读取CSV文件
    2. 时间列格式化为标准格式 'YYYY-MM-DD HH:MM:SS'
    3. 按时间升序排列
    4. 去除重复记录
    """
    # 读取数据
    data = pd.read_csv(file_path)

    # 记录日志
    if logger:
        logger.info(f"数据加载完成 - 原始样本数: {len(data)}")
    else:
        print(f"数据加载完成 - 原始样本数: {len(data)}")

    # 时间格式化：转换为标准格式字符串
    data['time'] = pd.to_datetime(data['time']).dt.strftime('%Y-%m-%d %H:%M:%S')

    # 按时间升序排列
    data.sort_values(by='time', inplace=True, ascending=True)

    # 去重
    data.drop_duplicates(inplace=True)

    # 重置索引
    data.reset_index(drop=True, inplace=True)

    # 记录日志
    if logger:
        logger.info(f"数据预处理完成 - 去重后样本数: {len(data)}")
        logger.info(f"时间范围: {data['time'].iloc[0]} 至 {data['time'].iloc[-1]}")
    else:
        print(f"数据预处理完成 - 去重后样本数: {len(data)}")

    return data


if __name__ == '__main__':
    # 测试数据预处理功能
    data = data_preprocessing('../data/train.csv')
    print(data.head())
