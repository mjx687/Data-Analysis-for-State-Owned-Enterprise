
# 📡 电信客户流失预测与分析

**目标**：基于用户属性与行为构建逻辑回归模型，预测是否流失，并解读关键影响因素。

## 数据
- Telco-Customer-Churn.csv

## 使用步骤
1. 将 `Telco-Customer-Churn.csv` 放入 `data/`
2. 安装依赖：`pip install -r ../requirements.txt`
3. 打开并运行 `Telecom_Churn_Analysis.ipynb`
4. 图表会保存到 `images/`：
   - `confusion_matrix.png`
   - `feature_importance.png`
   - （扩展）`churn_rate_by_contract.png`

## 技术
`Python` `Pandas` `Matplotlib` `Seaborn` `scikit-learn`