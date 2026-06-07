import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create folder for charts
os.makedirs("charts", exist_ok=True)

# Load dataset
df = pd.read_csv("predictive_maintenance.csv")

# BASIC INFORMATION

print("="*50)
print("DATASET SHAPE")
print(df.shape)

print("\nFAILURE DISTRIBUTION")
print(df['Target'].value_counts())

print("\nFAILURE PERCENTAGE")
print(df['Target'].value_counts(normalize=True)*100)

print("\nMACHINE TYPES")
print(df['Type'].value_counts())

print("\nFAILURE TYPES")
print(df['Failure Type'].value_counts())

# FAILURE DISTRIBUTION

plt.figure(figsize=(6,4))
sns.countplot(x='Target', data=df)
plt.title('Machine Failure Distribution')
plt.savefig('charts/failure_distribution.png')
plt.close()

# MACHINE TYPE

plt.figure(figsize=(6,4))
sns.countplot(x='Type', data=df)
plt.title('Machine Type Distribution')
plt.savefig('charts/machine_type_distribution.png')
plt.close()

# FAILURE BY MACHINE TYPE

plt.figure(figsize=(6,4))
sns.countplot(x='Type', hue='Target', data=df)
plt.title('Machine Failure by Machine Type')
plt.savefig('charts/failure_by_machine_type.png')
plt.close()

# CORRELATION HEATMAP

numeric_columns = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]',
    'Target'
]

plt.figure(figsize=(10,8))
sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title('Sensor Correlation Heatmap')
plt.savefig('charts/correlation_heatmap.png')
plt.close()

# AIR TEMPERATURE

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Target',
    y='Air temperature [K]',
    data=df
)
plt.title('Air Temperature vs Failure')
plt.savefig('charts/air_temperature_vs_failure.png')
plt.close()

# PROCESS TEMPERATURE

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Target',
    y='Process temperature [K]',
    data=df
)
plt.title('Process Temperature vs Failure')
plt.savefig('charts/process_temperature_vs_failure.png')
plt.close()

# RPM ANALYSIS

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Target',
    y='Rotational speed [rpm]',
    data=df
)
plt.title('RPM vs Failure')
plt.savefig('charts/rpm_vs_failure.png')
plt.close()

# TORQUE ANALYSIS

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Target',
    y='Torque [Nm]',
    data=df
)
plt.title('Torque vs Failure')
plt.savefig('charts/torque_vs_failure.png')
plt.close()

# TOOL WEAR ANALYSIS

plt.figure(figsize=(8,5))
sns.boxplot(
    x='Target',
    y='Tool wear [min]',
    data=df
)
plt.title('Tool Wear vs Failure')
plt.savefig('charts/tool_wear_vs_failure.png')
plt.close()

# FAILURE TYPE

plt.figure(figsize=(10,5))
sns.countplot(
    y='Failure Type',
    data=df,
    order=df['Failure Type'].value_counts().index
)
plt.title('Failure Type Distribution')
plt.savefig('charts/failure_type_distribution.png')
plt.close()

# EXPORT CLEAN DATA

df.to_csv(
    "cleaned_predictive_maintenance.csv",
    index=False
)

print("\nAnalysis Complete!")
print("Charts saved inside 'charts' folder.")
print("Clean dataset saved as 'cleaned_predictive_maintenance.csv'")