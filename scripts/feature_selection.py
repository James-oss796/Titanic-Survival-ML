import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

# 1. Remove non-numeric columns
numeric_features = ['Age', 'Fare', 'Fare_per_person', 'FamilySize', 'Pclass_Fare', 'Age_Title']

# 2. Separate features and target
X = titanic_data.drop("Survived", axis=1)
y = titanic_data["Survived"]

# 3. Correlation analysis
corr_matrix = X.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot= True, cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.show()

# Detect highly correlated features (>0.8)

corr_pairs = corr_matrix.abs().unstack()
high_corr = corr_pairs[(corr_pairs > 0.8) & (corr_pairs < 1)]

print("Highly correlated features:")
print(high_corr)

# 4. Random Forest Feature Importance
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X, y)

importances = pd.Series(rf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

print("\nTop Features:")
print(importances.head(20))

plt.figure(figsize=(12,6))
sns.barplot(x=importances[:20], y=importances.index[:20])
plt.title("Top 20 Feature Importances")
plt.show()

# 5. Recursive Feature Elimination
rfe_model = RandomForestClassifier(n_estimators=200, random_state=42)

rfe = RFE(
    estimator=rfe_model,
    n_features_to_select=12
)

rfe.fit(X, y)

selected_features = X.columns[rfe.support_]

print("\nSelected Features:")
print(selected_features)

# 6. Final Feature Dataset
X_selected = X[selected_features]

print("\nFinal dataset shape:")
print(X_selected.shape)