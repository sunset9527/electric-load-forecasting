"""
电力负荷预测训练模块
基于XGBoost实现多变量单步电力负荷预测，包含完整的数据分析、特征工程、模型训练与评估流程
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
from utils.log import Logger
from utils.common import data_preprocessing
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import joblib

# 设置中文字体
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12


class PowerLoadModel:
    """
    电力负荷预测模型训练类

    负责初始化日志系统、加载训练数据、管理整个训练流程
    """

    def __init__(self):
        """
        初始化电力负荷模型训练器
        """
        # 拼接日志文件名
        logfile_name = 'train_' + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        # 创建日志对象
        self.logfile = Logger('../', logfile_name).get_logger()
        self.logfile.info("=" * 50)
        self.logfile.info("开始训练电力负荷预测模型")
        self.logfile.info("=" * 50)
        # 加载数据源
        self.data_source = data_preprocessing(file_path='../data/train.csv', logger=self.logfile)


def ana_data(data, logger):
    """
    数据探索性分析，查看数据整体分布情况

    Parameters:
    -----------
    data : pandas.DataFrame
        原始电力负荷数据
    logger : Logger
        日志记录器

    Returns:
    --------
    tuple : (work_load_mean, holiday_load_mean) 工作日和周末平均负荷
    """
    ana_data = data.copy()

    # 提取时间特征用于分析
    ana_data['hour'] = ana_data['time'].str[11:13].astype(int)
    ana_data['month'] = ana_data['time'].str[5:7].astype(int)
    ana_data['weekday'] = ana_data['time'].apply(lambda x: pd.to_datetime(x).weekday())
    ana_data['is_holiday'] = ana_data['weekday'].apply(lambda x: 1 if x in [5, 6] else 0)

    # 计算工作日与周末的平均负荷
    work_load_mean = ana_data[ana_data['is_holiday'] == 0].power_load.mean()
    holiday_load_mean = ana_data[ana_data['is_holiday'] == 1].power_load.mean()

    logger.info(f"数据探索分析 - 样本数量: {len(data)}")
    logger.info(f"数据探索分析 - 工作日平均负荷: {work_load_mean:.2f}")
    logger.info(f"数据探索分析 - 周末平均负荷: {holiday_load_mean:.2f}")

    return work_load_mean, holiday_load_mean


def feature_engineering(data, logger):
    """
    特征工程：提取时间特征、历史负荷特征、工作日/假期特征

    Parameters:
    -----------
    data : pandas.DataFrame
        原始电力负荷数据
    logger : Logger
        日志记录器

    Returns:
    --------
    tuple : (feature_data, feature_cols, target_col)
        - feature_data: 处理后的特征数据
        - feature_cols: 特征列名列表
        - target_col: 目标列名
    """
    feature_data = data.copy()
    logger.info("开始特征工程...")

    # 1. 时间特征提取：小时(0-23)、月份(1-12)、星期几(0-6)
    feature_data['hour'] = feature_data['time'].str[11:13].astype(int)
    feature_data['month'] = feature_data['time'].str[5:7].astype(int)
    feature_data['weekday'] = feature_data['time'].apply(lambda x: pd.to_datetime(x).weekday())

    # 2. 工作日/假期特征
    feature_data['is_holiday'] = feature_data['weekday'].apply(lambda x: 1 if x in [5, 6] else 0)

    # 3. 热编码：对hour、month进行独热编码
    feature_data = pd.get_dummies(feature_data, columns=['hour', 'month'])

    # 4. 历史负荷特征：前1/2/3小时负荷
    feature_data['前1小时'] = feature_data['power_load'].shift(1)
    feature_data['前2小时'] = feature_data['power_load'].shift(2)
    feature_data['前3小时'] = feature_data['power_load'].shift(3)

    # 5. 昨日同时刻负荷特征
    feature_data['yesterday_load'] = feature_data['power_load'].shift(24)

    # 6. 剔除出现空值的样本（前24小时数据无法构造完整特征）
    feature_data = feature_data.dropna().reset_index(drop=True)

    # 7. 删除时间列，整理特征
    feature_data = feature_data.drop(columns=['time'])

    feature_cols = feature_data.drop(columns=['power_load']).columns.tolist()
    target_col = 'power_load'

    logger.info(f"特征工程完成 - 样本数量: {len(feature_data)}")
    logger.info(f"特征数量: {len(feature_cols)}")
    logger.info(f"特征列: {feature_cols}")

    return feature_data, feature_cols, target_col


def calculate_metrics(y_true, y_pred):
    """
    计算回归模型评估指标

    Parameters:
    -----------
    y_true : array-like
        真实值
    y_pred : array-like
        预测值

    Returns:
    --------
    dict : 包含MAE、RMSE、R²的字典
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}


def model_train(data, feature_cols, target_col, logger):
    """
    模型训练与评估：包含XGBoost及基线模型对比

    Parameters:
    -----------
    data : pandas.DataFrame
        特征工程后的数据
    feature_cols : list
        特征列名列表
    target_col : str
        目标列名
    logger : Logger
        日志记录器

    Returns:
    --------
    dict : 各模型的评估指标及训练好的模型
    """
    logger.info("=" * 50)
    logger.info("开始模型训练")
    logger.info("=" * 50)

    # 数据集切分
    x = data[feature_cols]
    y = data[target_col]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=3)

    logger.info(f"训练集大小: {len(x_train)}, 测试集大小: {len(x_test)}")

    # 定义模型字典
    models = {
        'LinearRegression': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1
        )
    }

    # 存储各模型结果
    results = {}
    trained_models = {}

    # 训练每个模型
    for name, model in models.items():
        logger.info(f"\n训练模型: {name}")
        logger.info(f"开始时间: {datetime.datetime.now()}")

        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        # 计算评估指标
        metrics = calculate_metrics(y_test, y_pred)
        results[name] = metrics
        trained_models[name] = model

        logger.info(f"{name} - MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, R²: {metrics['R2']:.4f}")
        logger.info(f"结束时间: {datetime.datetime.now()}")

    # 打印对比表格
    logger.info("\n" + "=" * 70)
    logger.info("模型性能对比")
    logger.info("=" * 70)
    logger.info(f"{'模型':<20} {'MAE':<15} {'RMSE':<15} {'R²':<15}")
    logger.info("-" * 70)
    for name, metrics in results.items():
        logger.info(f"{name:<20} {metrics['MAE']:<15.4f} {metrics['RMSE']:<15.4f} {metrics['R2']:<15.4f}")
    logger.info("=" * 70)

    # 保存最佳模型（XGBoost）
    best_model = trained_models['XGBoost']
    joblib.dump(best_model, '../model/xgb_power_load.pkl')
    logger.info("XGBoost模型已保存到 ../model/xgb_power_load.pkl")

    # 生成评估可视化
    visualization_results(y_test, y_pred, results, trained_models['XGBoost'], x_test, logger)

    return results, trained_models


def visualization_results(y_test, y_pred_xgb, results, xgb_model, x_test, logger):
    """
    生成评估可视化图表

    Parameters:
    -----------
    y_test : array-like
        测试集真实值
    y_pred_xgb : array-like
        XGBoost预测值
    results : dict
        各模型评估指标
    xgb_model : model
        训练好的XGBoost模型
    x_test : DataFrame
        测试集特征
    logger : Logger
        日志记录器
    """
    os.makedirs('../data/fig', exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. 真实值 vs 预测值散点图
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred_xgb, alpha=0.5, s=10, c='steelblue')
    # 添加对角线参考线
    min_val = min(y_test.min(), y_pred_xgb.min())
    max_val = max(y_test.max(), y_pred_xgb.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='理想预测线')
    ax1.set_xlabel('真实值')
    ax1.set_ylabel('预测值')
    ax1.set_title('真实值 vs 预测值 (XGBoost)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 误差分布直方图
    ax2 = axes[0, 1]
    errors = y_test - y_pred_xgb
    ax2.hist(errors, bins=50, color='steelblue', edgecolor='white', alpha=0.7)
    ax2.axvline(x=0, color='r', linestyle='--', lw=2, label='零误差线')
    ax2.set_xlabel('预测误差')
    ax2.set_ylabel('频数')
    ax2.set_title(f'预测误差分布 (MAE={results["XGBoost"]["MAE"]:.2f})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 模型对比柱状图 - MAE
    ax3 = axes[1, 0]
    model_names = list(results.keys())
    mae_values = [results[m]['MAE'] for m in model_names]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    bars = ax3.bar(model_names, mae_values, color=colors, edgecolor='white')
    ax3.set_ylabel('MAE (kW)')
    ax3.set_title('各模型MAE对比')
    for bar, val in zip(bars, mae_values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. 模型对比柱状图 - RMSE
    ax4 = axes[1, 1]
    rmse_values = [results[m]['RMSE'] for m in model_names]
    bars = ax4.bar(model_names, rmse_values, color=colors, edgecolor='white')
    ax4.set_ylabel('RMSE (kW)')
    ax4.set_title('各模型RMSE对比')
    for bar, val in zip(bars, rmse_values):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('../data/fig/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    logger.info("评估可视化图表已保存到 ../data/fig/model_comparison.png")


# 主程序入口
if __name__ == '__main__':
    # 1. 初始化模型
    pm = PowerLoadModel()

    # 2. 数据探索性分析（可选）
    work_mean, holiday_mean = ana_data(pm.data_source, pm.logfile)

    # 3. 特征工程
    feature_data, feature_cols, target_col = feature_engineering(pm.data_source, pm.logfile)

    # 4. 模型训练与评估
    results, trained_models = model_train(feature_data, feature_cols, target_col, pm.logfile)

    pm.logfile.info("=" * 50)
    pm.logfile.info("训练流程完成！")
    pm.logfile.info("=" * 50)
