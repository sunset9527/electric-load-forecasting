"""
电力负荷预测模块
基于训练好的XGBoost模型，实现批量时间序列预测与结果可视化
"""
import os
import pandas as pd
import datetime
from utils.log import Logger
from utils.common import data_preprocessing
from sklearn.metrics import mean_absolute_error
import matplotlib.ticker as mick
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import joblib

plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12


class PowerLoadPredict:
    """
    电力负荷预测类

    负责加载模型、进行批量预测、评估预测效果

    Attributes:
    -----------
    data_source : pandas.DataFrame
        预测数据源
    time_load_dict : dict
        时间到负荷的映射字典，用于快速查找历史负荷
    logger : Logger
        日志记录器
    """

    def __init__(self, file_path):
        """
        初始化电力负荷预测器

        Parameters:
        -----------
        file_path : str
            预测数据文件路径
        """
        # 拼接日志文件名
        logfile_name = 'predict_' + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        # 创建日志对象
        self.logger = Logger('../', logfile_name).get_logger()
        self.logger.info("=" * 50)
        self.logger.info("初始化电力负荷预测器")
        self.logger.info("=" * 50)

        # 加载数据源
        self.data_source = data_preprocessing(file_path, logger=self.logger)

        # 将历史数据转化为字典，用于快速查找
        self.time_load_dict = self.data_source.set_index('time').power_load.to_dict()

        self.logger.info(f"历史数据字典大小: {len(self.time_load_dict)} 条")


def pred_feature_extract(data_dict, time, logger, train_mean=None):
    """
    预测特征提取：根据给定时间构建模型输入特征

    Parameters:
    -----------
    data_dict : dict
        历史时间-负荷映射字典
    time : str
        待预测的时间点，格式：'YYYY-MM-DD HH:MM:SS'
    logger : Logger
        日志记录器
    train_mean : float, optional
        训练集负荷均值，用于填充缺失值

    Returns:
    --------
    tuple : (feature_df, feature_names)
        - feature_df: 特征DataFrame
        - feature_names: 特征列名列表
    """
    # 默认使用训练集均值填充，若未提供则使用600
    fill_value = train_mean if train_mean is not None else 600

    # 定义特征名称（需与训练时完全一致）
    feature_names = [
        # 小时热编码特征 (hour_0 ~ hour_23)
        'hour_0', 'hour_1', 'hour_2', 'hour_3', 'hour_4', 'hour_5',
        'hour_6', 'hour_7', 'hour_8', 'hour_9', 'hour_10', 'hour_11',
        'hour_12', 'hour_13', 'hour_14', 'hour_15', 'hour_16', 'hour_17',
        'hour_18', 'hour_19', 'hour_20', 'hour_21', 'hour_22', 'hour_23',
        # 月份热编码特征 (month_1 ~ month_12)
        'month_1', 'month_2', 'month_3', 'month_4', 'month_5', 'month_6',
        'month_7', 'month_8', 'month_9', 'month_10', 'month_11', 'month_12',
        # 工作日/假期特征
        'is_holiday',
        # 历史负荷特征
        '前1小时', '前2小时', '前3小时', 'yesterday_load'
    ]

    # 1. 小时特征（独热编码）
    hour_part = []
    pred_hour = int(time[11:13])  # 提取小时
    for i in range(24):
        hour_part.append(1 if pred_hour == i else 0)

    # 2. 月份特征（独热编码）
    month_part = []
    pred_month = int(time[5:7])  # 提取月份
    for i in range(1, 13):
        month_part.append(1 if pred_month == i else 0)

    # 3. 工作日/假期特征
    weekday = pd.to_datetime(time).weekday()
    is_holiday = 1 if weekday in [5, 6] else 0

    # 4. 历史负荷特征
    # 前1小时负荷
    last_1h_time = (pd.to_datetime(time) - pd.Timedelta(hours=1)).strftime('%Y-%m-%d %H:%M:%S')
    last_1h_load = data_dict.get(last_1h_time, fill_value)

    # 前2小时负荷
    last_2h_time = (pd.to_datetime(time) - pd.Timedelta(hours=2)).strftime('%Y-%m-%d %H:%M:%S')
    last_2h_load = data_dict.get(last_2h_time, fill_value)

    # 前3小时负荷
    last_3h_time = (pd.to_datetime(time) - pd.Timedelta(hours=3)).strftime('%Y-%m-%d %H:%M:%S')
    last_3h_load = data_dict.get(last_3h_time, fill_value)

    # 昨日同时刻负荷
    last_day_time = (pd.to_datetime(time) - pd.Timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S')
    last_day_load = data_dict.get(last_day_time, fill_value)

    # 组合所有特征
    his_part = [is_holiday, last_1h_load, last_2h_load, last_3h_load, last_day_load]
    feature_list = [hour_part + month_part + his_part]

    # 转换为DataFrame
    feature_df = pd.DataFrame(feature_list, columns=feature_names)

    return feature_df, feature_names


def prediction_plot(data):
    """
    绘制真实负荷与预测负荷对比图

    Parameters:
    -----------
    data : pandas.DataFrame
        包含'预测时间'、'真实负荷'、'预测负荷'三列的DataFrame
    """
    os.makedirs('../data/fig', exist_ok=True)

    fig = plt.figure(figsize=(20, 8))
    ax = fig.add_subplot()

    # 绘制真实值和预测值曲线
    ax.plot(data['预测时间'], data['真实负荷'], label='真实负荷', alpha=0.7, linewidth=1.5)
    ax.plot(data['预测时间'], data['预测负荷'], label='预测负荷', alpha=0.7, linewidth=1.5)

    # 设置标题和标签
    ax.set_title('电力负荷预测结果对比', fontsize=14, fontweight='bold')
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel('负荷值 (kW)', fontsize=12)
    ax.legend(loc='best', fontsize=11)

    # 设置x轴日期格式
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.xticks(rotation=45)

    # 添加网格
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../data/fig/prediction_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


# 主程序入口
if __name__ == '__main__':
    # 1. 创建预测器对象
    pp = PowerLoadPredict('../data/test.csv')

    # 2. 加载训练好的模型
    model_path = '../model/xgb_power_load.pkl'
    if not os.path.exists(model_path):
        pp.logger.error(f"模型文件不存在: {model_path}")
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    estimator = joblib.load(model_path)
    pp.logger.info(f"模型加载成功: {model_path}")

    # 3. 确定要预测的时间段（测试集中时间大于等于此时间点）
    pre_time = pp.data_source['time'][pp.data_source['time'] >= '2015-08-01 00:00:00']
    pp.logger.info(f"待预测时间点数量: {len(pre_time)}")

    # 4. 计算训练集均值用于填充缺失值（这里使用估算值，实际应从训练阶段保存）
    train_mean = pp.data_source['power_load'].mean()
    pp.logger.info(f"训练集负荷均值(用于填充): {train_mean:.2f}")

    # 5. 批量预测
    evaluate_list = []

    for i, time in enumerate(pre_time):
        # 只使用历史数据构造特征（模拟真实预测场景）
        time_load_dict_masked = {k: v for k, v in pp.time_load_dict.items() if k < time}

        # 提取特征并预测
        feature_df, feature_names = pred_feature_extract(
            time_load_dict_masked, time, pp.logger, train_mean
        )
        y_pre = estimator.predict(feature_df)[0]

        # 获取真实值用于评估
        true_value = pp.time_load_dict.get(time, train_mean)

        evaluate_list.append([time, true_value, y_pre])

        # 每100条记录打印一次进度
        if (i + 1) % 100 == 0:
            pp.logger.info(f"预测进度: {i + 1}/{len(pre_time)}")

    # 6. 转换为DataFrame
    evaluate_df = pd.DataFrame(evaluate_list, columns=['预测时间', '真实负荷', '预测负荷'])

    # 7. 计算评估指标
    mae = mean_absolute_error(evaluate_df['真实负荷'], evaluate_df['预测负荷'])
    pp.logger.info(f"\n预测评估结果:")
    pp.logger.info(f"平均绝对误差 (MAE): {mae:.4f}")

    # 8. 绘制预测结果对比图
    prediction_plot(evaluate_df)
    pp.logger.info("预测结果对比图已保存到 ../data/fig/prediction_comparison.png")

    # 9. 保存预测结果
    evaluate_df.to_csv('../data/prediction_results.csv', index=False)
    pp.logger.info("预测结果已保存到 ../data/prediction_results.csv")

    pp.logger.info("=" * 50)
    pp.logger.info("预测流程完成！")
    pp.logger.info("=" * 50)
