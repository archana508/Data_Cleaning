# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# LOAD DATASET
df = pd.read_csv("titanic.csv")

# DISPLAY FIRST 5 ROWS
print("FIRST 5 ROWS")
print(df.head())

# CHECK MISSING VALUES
print("\nMISSING VALUES")
print(df.isnull().sum())

# HANDLE MISSING VALUES
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# DROP CABIN COLUMN
df.drop('Cabin', axis=1, inplace=True)

# REMOVE DUPLICATES
df.drop_duplicates(inplace=True)

# SAVE CLEANED DATA
df.to_csv("cleaned_titanic.csv", index=False)

# ------------------ GRAPHS ------------------ #

# 1. BOXPLOT OF AGE
plt.figure(figsize=(6,4))
sns.boxplot(x=df['Age'])
plt.title("Boxplot of Age")
plt.savefig("boxplot_age.png")
plt.show()

# 2. AGE HISTOGRAM
plt.figure(figsize=(6,4))
plt.hist(df['Age'], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("age_histogram.png")
plt.show()

# 3. SURVIVAL COUNT
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

# 4. GENDER DISTRIBUTION
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df)
plt.title("Gender Distribution")
plt.savefig("gender_distribution.png")
plt.show()

# 5. HEATMAP
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()

print("\nDATA CLEANING COMPLETED")
print("CLEANED FILE SAVED AS cleaned_titanic.csv")
print("GRAPHS SAVED SUCCESSFULLY")