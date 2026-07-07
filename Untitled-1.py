# ==========================================
# TITANIC DATA ANALYSIS USING SEABORN DATASET
# ==========================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# Load Titanic Dataset
# -----------------------------
df = sns.load_dataset("titanic")

print("="*50)
print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# -----------------------------
# Data Cleaning
# -----------------------------

# Fill missing Age values with median
df['age'] = df['age'].fillna(df['age'].median())

# Fill missing Embarked values with mode
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# Drop Cabin column because it has many missing values
df.drop(columns=['deck'], inplace=True)

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# -----------------------------
# Survival by Gender
# -----------------------------
print("\nSurvival Rate by Gender")
gender_survival = df.groupby('sex')['survived'].mean()
print(gender_survival)

# -----------------------------
# Survival by Passenger Class
# -----------------------------
print("\nSurvival Rate by Passenger Class")
class_survival = df.groupby('pclass')['survived'].mean()
print(class_survival)

# -----------------------------
# Survival by Age Group
# -----------------------------
bins = [0, 12, 19, 35, 60, 100]
labels = ['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']

df['AgeGroup'] = pd.cut(df['age'], bins=bins, labels=labels)

age_survival = df.groupby('AgeGroup')['survived'].mean()

print("\nSurvival Rate by Age Group")
print(age_survival)

# -----------------------------
# Plot 1: Survival by Gender
# -----------------------------
plt.figure(figsize=(6,4))
sns.barplot(x='sex', y='survived', data=df)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.show()

# -----------------------------
# Plot 2: Survival by Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.barplot(x='pclass', y='survived', data=df)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.show()

# -----------------------------
# Plot 3: Histogram of Age
# -----------------------------
plt.figure(figsize=(7,5))
plt.hist(df['age'], bins=20, edgecolor='black')
plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# -----------------------------
# Plot 4: Survival by Age Group
# -----------------------------
plt.figure(figsize=(7,5))
sns.barplot(x='AgeGroup', y='survived', data=df)
plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")
plt.show()

# -----------------------------
# Plot 5: Survival Count
# -----------------------------
plt.figure(figsize=(5,4))
sns.countplot(x='survived', data=df)
plt.title("Survival Count")
plt.xlabel("0 = Did Not Survive, 1 = Survived")
plt.show()

# -----------------------------
# Plot 6: Passenger Class Count
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='pclass', data=df)
plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class")
plt.show()

# -----------------------------
# Final Insights
# -----------------------------
print("\n" + "="*50)
print("FINAL INSIGHTS")
print("="*50)

print(f"\nFemale Survival Rate : {gender_survival['female']:.2%}")
print(f"Male Survival Rate   : {gender_survival['male']:.2%}")

print("\nPassenger Class Survival Rate")
print(class_survival)

print("\nAge Group Survival Rate")
print(age_survival)

print("\nConclusion")
print("1. Females survived more than males.")
print("2. First-class passengers had the highest survival rate.")
print("3. Third-class passengers had the lowest survival rate.")
print("4. Children generally had better survival chances.")
print("5. Missing Age values were replaced using the median.")
print("6. Missing Embarked values were replaced using the mode.")
print("7. The deck column was removed because it contained many missing values.")