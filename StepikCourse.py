import pandas as pd
import numpy as np

df = pd.read_csv('cats.csv')

def entropy(series):
    counts = series.value_counts()
    probs = counts / len(series)
    return -sum(probs * np.log2(probs))

for col in ['Шерстист', 'Гавкает', 'Лазает по деревьям']:
    for val in [0, 1]:
        group = df[df[col] == val]['Вид']
        if len(group) == 0:
            print(f'{col}={val}: нет данных')
        else:
            print(f'{col}={val}: энтропия = {round(entropy(group), 2)}')