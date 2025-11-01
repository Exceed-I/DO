import os
import pandas as pd

i = "XX"
j = "XX"

root_file_path = f'XXX'
input_file_path = f'XXX'
output_file_path = f'XXX'

def analyze_csv_files(directory,out_path):

    results = []
    for filename in os.listdir(directory):
        if filename.endswith('.csv'):
            file_path = os.path.join(directory, filename)
            df = pd.read_csv(file_path,header=None)

            count_0 = df[df == 0].count().sum()
            count_1 = df[df == 1].count().sum()
            total = count_0 + count_1
            proportion_0 = count_0 / total if total > 0 else 0
            proportion_1 = count_1 / total if total > 0 else 0

            results.append((filename, count_0, count_1, proportion_0, proportion_1))

    with open(os.path.join(out_path, f'{j}_results.txt'), 'w') as f:
        for filename, count_0, count_1, proportion_0, proportion_1 in results:
            f.write(f"File: {filename}\n")
            f.write(f"0's: {count_0}, Prop: {proportion_0:.2f}\n")
            f.write(f"1's: {count_1}, Prop: {proportion_1:.2f}\n\n")

        for filename, count_0, count_1, proportion_0, proportion_1 in results:
            print(f"File: {filename}")
            print(f"0's: {count_0}, Prop: {proportion_0:.2f}")
            print(f"1's: {count_1}, Prop: {proportion_1:.2f} \n")

    print("Complete!")

    return results

if __name__ == "__main__":
    res = analyze_csv_files(input_file_path,output_file_path)

