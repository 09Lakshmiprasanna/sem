
import pandas as pd

df = pd.read_csv("genz_college_admission_prediction.csv")

# Remove completely empty rows and columns
df = df.dropna(how="all")
df = df.dropna(axis=1, how="all")

# Save with smaller file size
df.to_csv("genz_college_admission_prediction_small.csv",
          index=False, compression="gzip")

print("CSV compressed successfully!")
