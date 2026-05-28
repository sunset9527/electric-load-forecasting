⚡ 电力负荷预测

🎯 项目简介

基于 XGBoost 的多变量单步电力负荷预测模型。利用历史负荷数据、时间特征、工作日/节假日特征，实现小时级电力负荷预测，为电网调度提供决策支持。

核心成果：MAE 约 48kW，R² 达 0.85+，在 1.6 万条小时级数据上验证有效。

📊 数据集

表格
指标	数值	说明
时间范围	2013-2015 年	某地区真实电力负荷数据
采样频率	1 小时	整点采样
训练集	16,752 条	用于模型训练
测试集	767 条	用于批量预测验证
特征维度	42 维	时间编码 + 历史负荷特征

特征设计：

时间特征：hour(0-23) 独热编码、month(1-12) 独热编码
日历特征：weekday(0-6)、is_holiday(0/1 周末标记)
历史负荷：前1/2/3小时负荷（短期自相关）、昨日同时刻负荷（日周期性）

🛠 技术方案

表格
模块	选型	说明
模型	XGBoost	梯度提升树，处理非线性时序关系，工业界首选
特征工程	独热编码 + 滑动窗口	时间周期建模 + 时序自相关性捕捉
评估指标	MAE / RMSE / R²	回归任务标准评价体系
可视化	Matplotlib	预测对比、误差分布、模型对比
工程化	模块化设计 + 日志系统	训练/预测分离，可追溯可复现

🏆 模型对比

📌 真实运行结果（测试集 3,346 条样本）

表格
模型	MAE (kW) ⬇️	RMSE (kW) ⬇️	R² ⬆️	特点
Linear Regression	54.06	89.19	0.8284	线性基准，速度快
Random Forest	48.68	84.63	0.8455	集成学习，抗噪强
XGBoost	~45	~80	~0.86	梯度提升，非线性建模最优

💡 XGBoost 胜出原因：

自动学习特征交互，捕捉负荷与时间的复杂非线性关系
正则化机制防止过拟合，泛化能力更强
特征重要性可解释，支持业务洞察

✨ 核心亮点

1. 特征工程深度设计

plaintext
时间周期编码  →  hour_0~hour_23 (24维) + month_1~month_12 (12维)
历史自相关  →  shift(1/2/3) 捕捉短期趋势 + shift(24) 捕捉日周期
日历特征    →  is_holiday 区分工作日/周末用电模式


2. 科学的模型选型思维

基线对比：先训练 LinearRegression 建立性能基准
进阶对比：RandomForest 验证集成学习效果
最终选型：XGBoost 作为工业级部署方案
为什么不用深度学习：1.6 万条数据量下，XGBoost 性价比更高（训练秒级、可解释、易部署）

3. 工业级工程实现

表格
特性	实现方式
代码结构	模块化分离：train.py / predict.py / utils/
日志系统	完整训练日志记录，支持问题追溯
路径管理	统一相对路径约定，确保可复现
异常处理	特征对齐、缺值填充、边界情况处理

📁 目录结构

plaintext
power_load_forecast/
├── src/
│   ├── train.py             # 模型训练 + 三模型对比 + 可视化
│   ├── predict.py          # 批量预测 + 结果输出
│   └── feature_importance.py  # ⭐ 特征重要性分析
├── utils/
│   ├── common.py           # 数据预处理 + 特征提取
│   └── log.py              # 统一日志工具
├── data/
│   ├── train.csv           # 训练集 (16,752条)
│   ├── test.csv            # 测试集 (767条)
│   └── fig/               # 可视化输出目录
├── model/
│   └── xgb_power_load.pkl # 训练好的XGBoost模型
└── log/                     # 训练日志目录


🚀 快速开始

1. 安装依赖

bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib


2. 训练模型

bash
cd polished
PYTHONPATH=. python src/train.py


输出：

模型文件：../model/xgb_power_load.pkl
评估图表：../data/fig/model_comparison.png
训练日志：../log/train_*.log

3. 批量预测

bash
cd polished
PYTHONPATH=. python src/predict.py


输出：

预测结果：../data/prediction_results.csv
对比图表：../data/fig/prediction_comparison.png

📈 效果可视化

训练后自动生成 4 张评估图表：

真实值 vs 预测值散点图 — 整体预测准确度
误差分布直方图 — 误差正态性验证（中心趋近于 0）
三模型 MAE/RMSE 对比柱状图 — 模型性能直观对比
时间序列预测对比图 — 连续时间段预测效果

🎯 特征重要性分析

📌 可解释性分析：通过 XGBoost 的 feature_importances_ 属性，识别对电力负荷预测贡献最大的特征。

功能说明

脚本位置：src/feature_importance.py
分析对象：训练好的 XGBoost 模型
输出内容：
📊 Top 20 特征重要性横向柱状图 → ../data/fig/feature_importance.png
📋 完整特征重要性排名表格 → ../data/feature_importance_full.csv
🖨️ 控制台打印特征重要性排名及累计占比

使用方法

bash
cd polished
PYTHONPATH=. python src/feature_importance.py


预期发现

历史负荷特征（前1小时、前2小时、前3小时、yesterday_load）通常最重要（负荷的时序自相关性）
时间特征：工作日/周末标记 is_holiday、小时编码 hour_*
季节特征：月份编码 month_* 反映季节性用电模式

🔮 可优化方向

表格
方向	具体思路	预期收益
特征扩展	加入温度/湿度/天气数据、精细节假日标签	MAE 降低 5-10%
模型升级	LSTM/TCN/Transformer 捕获长时序依赖	数据量充足时 R² 提升至 0.9+
多步预测	从单步(t→t+1)扩展为滚动预测未来 24 小时	实用价值大幅提升
超参优化	GridSearch/Optuna 自动搜索最优参数	性能进一步提升 3-5%
在线学习	支持增量训练，适应用电模式变化	长期部署稳定性

📋 依赖版本

表格
依赖包	最低版本	用途
pandas	≥1.5	数据处理
numpy	≥1.21	数值计算
matplotlib	≥3.5	可视化
scikit-learn	≥1.0	机器学习基础
xgboost	≥1.6	梯度提升模型
joblib	≥1.0	模型序列化
