
# ⚡ 电网负荷预测与可视化分析

**目标**：使用历史负荷数据构建简单的回归模型，预测未来负荷，并输出可视化图表。

## 数据
- PJME_hourly.csv（小时级电网负荷）

## 使用步骤
1. 将 `PJME_hourly.csv` 放入 `data/`
2. 安装依赖：`pip install -r ../requirements.txt`
3. 打开并运行 `Electric_Load_Forecasting.ipynb`
4. 图表会保存到 `images/`：
   - `load_trend_chart.png`
   - `prediction_vs_actual.png`

## 技术
`Python` `Pandas` `Matplotlib` `Seaborn` `scikit-learn`