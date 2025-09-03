import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 路径准备
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "Telco-Customer-Churn.csv")
IMG_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

# 1) 读数据
df = pd.read_csv(DATA_PATH)
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.fillna(0, inplace=True)

# 2) 编码
label_enc = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = label_enc.fit_transform(df[col])

# 3) 划分数据
X = df.drop("Churn", axis=1)
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4) 训练与评估
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)

acc = accuracy_score(y_test, preds)
print(f"[Project 2] Accuracy: {acc:.4f}")
print("[Project 2] Classification report:")
print(classification_report(y_test, preds))

# 5) 混淆矩阵
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "confusion_matrix.png"))
plt.close()

# 6) Top-10 系数
coef = pd.Series(model.coef_[0], index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8,5))
coef.head(10).plot(kind="barh")
plt.title("Top-10 Features (by coefficient)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "feature_importance.png"))
plt.close()

print("[Project 2] Images saved to:", IMG_DIR)