import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/names.csv", index_col=False, header=None)

print(df.head())

names = df[0].values

lens = list(map(len, names))

print("Max length:", max(lens))
print("Min length:", min(lens))
print("Mean length:", sum(lens) / len(lens))

plt.figure(figsize=(10, 6))
bins = range(min(lens), max(lens) + 2)  # one bin per length
plt.hist(lens, bins=bins, edgecolor="black", color="skyblue")

# Labels and title
plt.xlabel("Name Length")
plt.ylabel("Frequency")
plt.title("Distribution of Name Lengths")
plt.xticks(bins)
plt.grid(axis="y", linestyle="--", alpha=0.7)

plt.tight_layout()
plt.show()
