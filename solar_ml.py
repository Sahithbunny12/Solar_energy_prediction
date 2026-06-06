import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("  SOLAR ENERGY PREDICTION - ML PROJECT")
print("="*50)

# ── Load Data ─────────────────────────────────────
print("\n[1] Loading dataset...")
df = pd.read_csv('SolarPrediction.csv')
print(f"    Shape: {df.shape}")
print(f"    Columns: {df.columns.tolist()}")
print(df.head(3))

# ── Preprocess ────────────────────────────────────
print("\n[2] Preprocessing...")
import re
df['Data'] = pd.to_datetime(df['Data'])
df['Month'] = df['Data'].dt.month
df['Day']   = df['Data'].dt.day
df['Year']  = df['Data'].dt.year

df['Time'] = pd.to_datetime(df['Time'], format='mixed')
df['Hour']   = df['Time'].dt.hour
df['Minute'] = df['Time'].dt.minute
df['Second'] = df['Time'].dt.second

def extract_hour(t):
    try: return int(re.search(r'^\d+', str(t)).group(0))
    except: return 0
def extract_min(t):
    try: return int(re.search(r':(\d+)', str(t)).group(1))
    except: return 0

df['SunriseHour']   = df['TimeSunRise'].apply(extract_hour)
df['SunriseMinute'] = df['TimeSunRise'].apply(extract_min)
df['SunsetHour']    = df['TimeSunSet'].apply(extract_hour)
df['SunsetMinute']  = df['TimeSunSet'].apply(extract_min)

df.drop(['Data','Time','TimeSunRise','TimeSunSet'], axis=1, inplace=True)
df.dropna(inplace=True)
print(f"    Clean shape: {df.shape}")

# ── Features & Target ─────────────────────────────
print("\n[3] Preparing features...")
X = df.drop('Radiation', axis=1)
y = df['Radiation']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)
print(f"    Train: {X_train.shape}, Test: {X_test.shape}")

# ── Correlation Heatmap ───────────────────────────
print("\n[4] Saving correlation heatmap...")
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()
print("    Saved: correlation_heatmap.png")

# ── Model 1: Linear Regression ────────────────────
print("\n[5] Training Linear Regression...")
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr   = r2_score(y_test, y_pred_lr)
print(f"    RMSE : {rmse_lr:.2f}")
print(f"    R²   : {r2_lr:.2f}")

# ── Model 2: Random Forest ────────────────────────
print("\n[6] Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf   = r2_score(y_test, y_pred_rf)
print(f"    RMSE : {rmse_rf:.2f}")
print(f"    R²   : {r2_rf:.2f}")

# ── Model 3: Extra Trees ──────────────────────────
print("\n[7] Training Extra Trees...")
et = ExtraTreesRegressor(n_estimators=100, random_state=42)
et.fit(X_train, y_train)
y_pred_et = et.predict(X_test)
rmse_et = np.sqrt(mean_squared_error(y_test, y_pred_et))
r2_et   = r2_score(y_test, y_pred_et)
print(f"    RMSE : {rmse_et:.2f}")
print(f"    R²   : {r2_et:.2f}")

# ── Model 4: XGBoost ──────────────────────────────
print("\n[8] Training XGBoost...")
xgb = XGBRegressor(learning_rate=0.1, max_depth=8, random_state=42)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb   = r2_score(y_test, y_pred_xgb)
print(f"    RMSE : {rmse_xgb:.2f}")
print(f"    R²   : {r2_xgb:.2f}")

# ── Model Comparison Plot ─────────────────────────
print("\n[9] Saving model comparison chart...")
models = ['Linear\nRegression','Random\nForest','Extra\nTrees','XGBoost']
r2s    = [r2_lr, r2_rf, r2_et, r2_xgb]
colors = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4']
plt.figure(figsize=(10,6))
bars = plt.bar(models, r2s, color=colors, width=0.5)
plt.ylim(0, 1.1)
plt.ylabel('R² Score', fontsize=13)
plt.title('Model Comparison — R² Score', fontsize=15)
for bar, val in zip(bars, r2s):
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
             f'{val:.3f}', ha='center', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.close()
print("    Saved: model_comparison.png")

# ── Actual vs Predicted Plot ──────────────────────
print("\n[10] Saving actual vs predicted plot...")
plt.figure(figsize=(10,6))
plt.scatter(y_test[:200], y_pred_xgb[:200], alpha=0.6, color='steelblue')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel('Actual Radiation', fontsize=13)
plt.ylabel('Predicted Radiation', fontsize=13)
plt.title('XGBoost — Actual vs Predicted', fontsize=15)
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.close()
print("    Saved: actual_vs_predicted.png")

# ── Final Summary ─────────────────────────────────
print("\n" + "="*50)
print("  FINAL RESULTS SUMMARY")
print("="*50)
print(f"  Linear Regression  →  R²: {r2_lr:.3f}  RMSE: {rmse_lr:.2f}")
print(f"  Random Forest      →  R²: {r2_rf:.3f}  RMSE: {rmse_rf:.2f}")
print(f"  Extra Trees        →  R²: {r2_et:.3f}  RMSE: {rmse_et:.2f}")
print(f"  XGBoost            →  R²: {r2_xgb:.3f}  RMSE: {rmse_xgb:.2f}")
print("\n  Best Model: XGBoost with R² =", f"{r2_xgb:.3f}")
print("  3 plots saved in project folder")
print("="*50)