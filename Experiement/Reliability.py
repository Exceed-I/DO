import os
import pandas as pd
from scipy.spatial.distance import hamming
import numpy as np

i = "XXX"
j = "XXX"

root_file_path = f'XXX'
directory_path = f'XXX'
output_file_path = f'XXX'

def calculate_hamming_distance(base, other):
    return hamming(base, other) * len(base)

def calculate_intra_die_hd(base_response, responses):
    k = len(responses)
    sum_hd = np.sum([calculate_hamming_distance(base_response, response) for response in responses])
    intra_die_hd = (sum_hd / k) / len(base_response) * 100
    return intra_die_hd

csv_files = [file for file in os.listdir(directory_path) if file.endswith('.csv')]

base_response = pd.read_csv(os.path.join(directory_path, f'{j}.csv'), header=None, index_col=False)[0]

other_responses = [pd.read_csv(os.path.join(directory_path, file), header=None, index_col=False)[0]
                   for file in csv_files if file != f'{j}.csv']

intra_die_hd = calculate_intra_die_hd(base_response, other_responses)
reliability = 100 - intra_die_hd

output_file = os.path.join(output_file_path, f'{i}_intra_die_hd_result.txt')

with open(output_file, 'w') as file:
    file.write(f"Intra-die Hamming Distance (HD): {intra_die_hd}%\n")
    file.write(f"reliability: {reliability}%\n")

print(f"BER: {intra_die_hd}%")
print(f"reliability: {reliability}%\n")

print(f"Complete!")
