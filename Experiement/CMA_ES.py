import numpy as np
from cma import CMAEvolutionStrategy

j = "XXX"

root_file_path = f'XXX'
npy_challenge_file_path = f'XXX'
npy_response_file_path = f'XXX'

def fitness_fun(weight, chal, resp, xor_num):

    stage_num = chal.shape[1]
    crp_num = chal.shape[0]

    if weight.shape[0] != (xor_num * (stage_num + 1)):
        print('Warning: weight.shape[0] != (xor_num * (stage_num +1)):')
    delay_para = weight.reshape(stage_num + 1, xor_num)

    C = 1 - 2 * chal

    C_linear = np.ones((crp_num, stage_num + 1))
    for i in range(stage_num - 1, -1, -1):
        C_linear[:, i] = C_linear[:, i + 1] * C[:, i]

    delay_sum = np.matmul(C_linear, delay_para)
    sum_prod = np.prod(delay_sum, axis=1)

    resp_predict = np.zeros(crp_num).astype(np.int8)
    resp_predict[sum_prod > 0] = 1

    err_rate = np.sum(resp ^ resp_predict) / crp_num * 100
    return err_rate


train_num = 180_000
test_num = 20_000
stage_num = 128
xor_num = 9
train_iterations = 200

crp_num = train_num + test_num

chal_data_set = np.load(npy_challenge_file_path)
resp_data_set = np.load(npy_response_file_path)

chal_train = chal_data_set[:train_num]
resp_train = resp_data_set[:train_num]
chal_test = chal_data_set[train_num:crp_num]
resp_test = resp_data_set[train_num:crp_num]

weight_size = (stage_num + 1) * xor_num

es = CMAEvolutionStrategy(weight_size * [0], 1)

es.optimize(fitness_fun, iterations=train_iterations, verb_disp=10, args=(chal_train, resp_train, xor_num))
res = es.result

error_rate = fitness_fun(res[0], chal_test, resp_test, xor_num)
print('Prediction Accuracy is: ', 100 - error_rate, '%')



