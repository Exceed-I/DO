import os
import numpy as np
import pandas as pd

i = "XXX"

def hamming_distance(seq1, seq2):
    return np.sum(seq1 != seq2)

def calculate_inter_die_hd(folder_path):
    file_names = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.csv')]

    sequences = [pd.read_csv(file, header=None).values.flatten() for file in file_names]

    m = len(sequences)
    n = len(sequences[0])

    total_hd = 0
    for u in range(m - 1):
        for v in range(u + 1, m):
            total_hd += hamming_distance(sequences[u], sequences[v])

    inter_die_hd = (2 / (m * (m - 1))) * (total_hd / n) * 100
    return inter_die_hd


def save_result_to_txt(result, output_path):
    with open(output_path, 'w') as file:
        file.write(f"Inter-die Hamming Distance (HD): {result:.2f}%\n")

if __name__ == "__main__":
    root_file_path = f'XXX'
    directory_path = f'XXX'
    output_file_path = f'XXX'

    inter_die_hd = calculate_inter_die_hd(directory_path)

    save_result_to_txt(inter_die_hd, output_file_path)

    print(f"Uniqueness: {inter_die_hd}%\n")

    print(f"Complete!")