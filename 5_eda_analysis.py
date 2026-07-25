"""
Exploratory Data Analysis (EDA) Project
Dataset: cleaned_titanic.csv
Goal: Uncover patterns, correlations, and key influencing factors
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = pd.read_csv('/home/claude/outputs/cleaned_titanic.csv')

# ---------- 1. STATISTICAL SUMMARY ----------
print("=== Statistical Summary ===")
print(df[['Age', 'Fare_capped', 'FamilySize', 'Pclass']].describe().round(2))

# ---------- 2. CORRELATION ANALYSIS ----------
num_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare_capped', 'HasCabin', 'FamilySize']
corr = df[num_cols].corr()
print("\n=== Correlation with Survived ===")
print(corr['Survived'].sort_values(ascending=False).round(3))

# ---------- 3. VISUAL EDA ----------
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Exploratory Data Analysis — Titanic Dataset', fontsize=18, fontweight='bold')

# Correlation heatmap
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=axes[0, 0])
axes[0, 0].set_title('Correlation Matrix')

# Age distribution split by survival
sns.kdeplot(data=df, x='Age', hue='Survived', fill=True, ax=axes[0, 1], palette='Set1')
axes[0, 1].set_title('Age Distribution by Survival')

# Fare vs Pclass
sns.boxplot(data=df, x='Pclass', y='Fare_capped', ax=axes[0, 2], palette='Blues')
axes[0, 2].set_title('Fare by Passenger Class')

# Survival by Title
title_surv = df.groupby('Title')['Survived'].mean().sort_values()
title_surv.plot(kind='barh', ax=axes[1, 0], color='steelblue')
axes[1, 0].set_title('Survival Rate by Title')
axes[1, 0].set_xlabel('Survival Rate')

# Survival by Family Size
sns.barplot(data=df, x='FamilySize', y='Survived', ax=axes[1, 1], color='coral')
axes[1, 1].set_title('Survival Rate by Family Size')

# Pairwise: Age vs Fare colored by survival
sns.scatterplot(data=df, x='Age', y='Fare_capped', hue='Survived', alpha=0.6, ax=axes[1, 2], palette='Set1')
axes[1, 2].set_title('Age vs Fare (colored by Survival)')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/home/claude/outputs/eda_dashboard.png', dpi=150, bbox_inches='tight')
print("\nSaved: eda_dashboard.png")
