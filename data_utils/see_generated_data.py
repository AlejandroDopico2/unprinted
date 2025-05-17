from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("generated_names.csv", index_col=False, header=None)

names = df[0].values

words = [word.lower() for name in names for word in name.split()]

word_counts = Counter(words)

filtered = {word: count for word, count in word_counts.items() if count > 3}

sorted_words = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[2:]

words, counts = zip(*sorted_words)

plt.figure(figsize=(12, 6))
plt.bar(words, counts, color="skyblue", edgecolor="black")

# Etiquetas y título
plt.xlabel("Palabra")
plt.ylabel("Frecuencia")
plt.title("Palabras que se repiten más de 3 veces")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.7)

plt.tight_layout()
plt.show()
