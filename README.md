⚡ 电力负荷预测

🎯 项目简介

基于 XGBoost 的多变量单步电力负荷预测模型。利用历史负荷数据、时间特征、工作日特征，实现小时级电力负荷预测，为电网调度提供决策支持。

核心成果：MAE 约 48kW，R² 达 0.85+，在 1.6 万条小时级数据上验证有效。

📊 数据集

时间范围	2013-2015 年，某地区真实电力负荷数据；采样频率	1 小时；训练集	16,752 条，用于模型训练；测试集	767 条，用于批量预测验证；特征维度	42 维，时间编码 + 历史负荷特征

特征设计：

时间特征：hour(0-23) 独热编码、month(1-12) 独热编码

日历特征：weekday(0-6)、is_holiday(0/1 周末标记)

历史负荷：前1/2/3小时负荷（短期自相关）、昨日同时刻负荷（日周期性）

🛠 技术方案

模型：XGBoost	梯度提升树，处理非线性时序关系，工业界首选

特征工程：独热编码 + 滑动窗口	时间周期建模 + 时序自相关性捕捉

评估指标：MAE / RMSE / R²	回归任务标准评价体系

可视化：Matplotlib	预测对比、误差分布、模型对比

工程化：模块化设计 + 日志系统	训练/预测分离，可追溯可复现

✨ 核心亮点

1. 特征工程深度设计

时间周期编码  →  hour_0 - hour_23 (24维) + month_1 - month_12 (12维)

历史自相关  →  shift(1/2/3) 捕捉短期趋势 + shift(24) 捕捉日周期

2. 科学的模型选型思维

基线对比：先训练 LinearRegression 建立性能基准

进阶对比：RandomForest 验证集成学习效果

最终选型：XGBoost 作为工业级部署方案

3. 工业级工程实现

代码结构：模块化分离：train.py / predict.py / utils/

日志系统：完整训练日志记录，支持问题追溯

路径管理：统一相对路径约定，确保可复现


📁 目录结构

plaintext

power_load_forecast/

├── src/

│   ├── train.py           

│   ├── predict.py        

│   └── feature_importance.py  

├── utils/

│   ├── common.py           

│   └── log.py        

├── data/

│   ├── train.csv           

│   ├── test.csv         

│   └── fig/              

├── model/

│   └── xgb_power_load.pkl 

└── log/               


🚀 快速开始

1. 安装依赖

bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib


2. 训练模型

bash
cd polished
PYTHONPATH=. python src/train.py


3. 批量预测

bash
cd polished
PYTHONPATH=. python src/predict.py

📈 效果可视化

训练后自动生成 4 张评估图表：

真实值 vs 预测值散点图 — 整体预测准确度

误差分布直方图 — 误差正态性验证（中心趋近于 0）

三模型 MAE/RMSE 对比柱状图 — 模型性能直观对比

时间序列预测对比图 — 连续时间段预测效果






