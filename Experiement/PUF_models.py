from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
from time import time
import random
import os
from copy import deepcopy, copy


def gen_challenge(num=10_000, chal_len=64, seed=None):
    if seed != None:
        np.random.seed(int(seed))

    chal = np.random.randint(0, 2, [num, chal_len])
    return chal


class puf_basic:
    @classmethod
    def ml_dat_gen(cls, chal, resp_folder):
        chal_numb = 1000_000
        stage_n = [32, 64, 128]
        path_k = [2, 3, 4, 5, 6]

        if not os.path.isdir(resp_folder):
            os.makedirs(resp_folder)

        for n in stage_n:
            for k in path_k:
                puf = cls.gen_new_puf(n, k)

                resp = cls.gen_resp(puf, chal[0:chal_numb, 0:n])

                print('ML data gen: chal_num = %d, chal_bits= %d, xor_num = %d, uniformity = %.4f' \
                      % (chal_numb, n, k, np.sum(resp) / chal_numb))

                puf_name = 'puf_' + str(n) + '_' + str(k)
                np.save(resp_folder + puf_name, puf)
                resp_name = 'puf_' + str(n) + '_' + str(k) + '_res_1M'
                np.save(resp_folder + resp_name, resp)

    @classmethod
    def gen_CRPs_PUF(cls, n, k, chal_num, seed=None):
        """
        n: Number of stages
        k: Number of PUF primitives
        chal_num: Number of CRPs
        seed: if seed is None, the CRPs generated each time will be different.
        """
        chal_numb = chal_num
        chal_bits = n
        xor_num = k

        if seed != None:
            np.random.seed(int(seed))

        chal = np.random.randint(0, 2, size=[chal_numb, chal_bits], dtype=np.int8)
        puf1 = cls.gen_new_puf(chal_bits, xor_num, seed=seed)

        crp_max = 10_000_000
        time_flag = time()
        if chal_numb <= crp_max:
            resp = cls.gen_resp(puf1, chal)
            crps_dat = np.concatenate((chal, resp.reshape(chal_numb, 1)), axis=1)
        else:  # if chal_numb is too large, we should divide it into many group
            cnt_loop = int(chal_numb / crp_max)
            resp = np.zeros(chal_numb, dtype=np.int8)
            for i in range(cnt_loop):
                inx_start = i * crp_max
                inx_end = (i + 1) * crp_max
                resp[inx_start:inx_end] = cls.gen_resp(puf1, chal[inx_start:inx_end, :])
                crps_dat = np.concatenate((chal[:inx_end, :], resp[:inx_end].reshape(inx_end, 1)), axis=1)
                print("Generated: %d CRPs. Consumed %.2fs" % (inx_end, time() - time_flag))
        return crps_dat, puf1

    def gen_CRPs_multiPUFs(self, resp_folder):
        """
        Generate CRPs of (32/64/128, 2/4/6/8)-OIPUF.
        For each setting, 100_000 CRPs will be generated.
        All the CRPs are stored into 'resp_folder'
        """
        test_numb = 1
        chal_numb = 100000
        n_set = [32, 64, 128]
        k_set = [2, 4, 6, 8]

        if not os.path.isdir(resp_folder):
            os.makedirs(resp_folder)

        rand = [0.0] * test_numb
        for chal_bits in n_set:
            for xor_num in k_set:
                print('OI PUF Test: chal_number = %d, chal_bits= %d, xor_num = %d' \
                      % (chal_numb, chal_bits, xor_num))
                chal = np.random.randint(0, 2, size=[chal_numb, chal_bits], dtype=np.int8)
                puf = self.gen_new_puf(chal_bits, xor_num)
                time1 = time()
                resp = self.gen_resp(puf, chal)
                rand = np.sum(resp) / chal_numb
                print(rand, time() - time1)
                np.save(resp_folder + 'resp' + str(chal_bits) + '_' + str(xor_num) + '.npy', resp)
                np.save(resp_folder + 'chal' + str(chal_bits) + '_' + str(xor_num) + '.npy', chal)


class oi_puf(puf_basic):
    var = 1  # stdandard deviation of normal MUX
    type = 'XORPUF'

    def __init__(self, processe_var=1):
        pass

    @classmethod
    def load(cls, file):
        puf = np.load(file, allow_pickle=True).item()
        return puf

    @classmethod
    def save(cls, file, puf):
        par = puf['par']
        tab = puf['tab']

        np.save(file, {'par': par, 'tab': tab})  # save .npy file

    @classmethod
    def gen_OIT(cls, stage_n, path_k, permutation=True, disarrange=True, seed=None):
        '''
        Generate OIT table
        permutation is True: one input port only connect one output port
        disarrange is True: with different input challenge, all connections are different
        '''
        if seed != None:
            np.random.seed(int(seed))

        tab = np.zeros([2, stage_n, path_k]).astype(np.int8)  # used to store normal PUF table
        for i in range(stage_n):
            if permutation:
                tab0 = np.random.permutation(path_k)  # generate random path, only one to one
                tab1 = np.random.permutation(path_k)  # generate random path, only one to one
                if disarrange:
                    while (tab0 == tab1).any():  # if any two elements is equal, regenerate path
                        tab1 = np.random.permutation(path_k)
            else:
                tab0 = np.random.choice(np.arange(path_k), path_k)  # generate random path, one to multiple
                tab1 = np.random.choice(np.arange(path_k), path_k)  # generate random path, one to multiple
                if disarrange:
                    while (tab0 == tab1).any():  # if any two elements is equal, regenerate path
                        tab1 = np.random.choice(np.arange(path_k), path_k)  # generate random path, one to multiple

            tab[0, i, :] = tab0
            tab[1, i, :] = tab1
        return tab

    @classmethod
    def gen_new_puf(cls, chal_bits, path_k, permutation=True, disarrange=True, average_delay=4, front_buf=0, end_buf=0,
                    seed=None):
        '''
        return 'puf': a dictionary containing three key-values.
             1.puf['tab'] is OI_PUF table information
             2.puf['par'] is the delay information of OI_PUF
             3.puf['arbiter'] is the delay information of nand gate in arbiter
        '''
        stage_n = chal_bits
        puf = {}
        arbiter_delay = cls.var * average_delay

        if seed != None:
            np.random.seed(int(seed))

        puf['tab'] = cls.gen_OIT(stage_n, path_k, permutation, disarrange)

        puf['par'] = np.zeros([2, stage_n, path_k])
        puf['par'][:, 0, :] = np.random.normal(0, cls.var + front_buf, [2, path_k])
        puf['par'][:, 1:stage_n - 1, :] = np.random.normal(0, cls.var, [2, stage_n - 2, path_k])
        puf['par'][:, stage_n - 1, :] = np.random.normal(0, cls.var + end_buf, [2, path_k])

        puf['arbiter'] = np.random.normal(arbiter_delay, 0.05, 2)

        puf['type'] = 'OIPUF'
        return puf

    @classmethod
    def gen_resp_fast(cls, puf, C, C_linear_onehot, noise=0, offset=False, md_arbiter=False):
        '''Generate response according to PUF parameters and linear onehot code
           puf: a dictionary containing two key-values.
                1.puf['tab'] is OI_PUF table information
                2.puf['par'] is the delay information of OI_PUF
                3.puf['arbiter'] is the delay information of nand gate in arbiter
            C: challenges
            offset == True: Arbiter has delay offset, used to evaluate randomness
            md_arbiter == True: Metastiability Detection Arbiter is used
        '''
        stage_n = puf['par'].shape[1]
        path_k = puf['par'].shape[2]
        num = C.shape[0]  # number of challenges

        puf_linerHot = C_linear_onehot

        puf_par = puf['par']

        delayDiff = np.zeros((num, 1, path_k))  # NOTE: '1' MUST NOT be lacked !!!!!!

        ########  Compute the sum of delay difference ############
        for i in range(stage_n):
            a = puf_par[C[:, i], i, :].reshape(num, 1, path_k)
            b = puf_linerHot[:, i, :, :]
            res = np.matmul(a, b)  # sum of delay difference

            delayDiff[:, :, :] = delayDiff[:, :, :] + res  # sum of delay difference
        delayDiff = delayDiff.reshape(num, path_k)

        ######## Environment Noise ##########
        delayNoise = np.random.normal(0, cls.var * noise * (stage_n ** (0.5)), (num, path_k))
        delayDiff = delayDiff + delayNoise  # add noise

        ############ Arbiter #############
        # c_tmp = C[:, -1]
        # diff_inv_inx = int(path_k/2)
        # delayDiff[c_tmp==1, : diff_inv_inx] = -delayDiff[c_tmp==1, : diff_inv_inx]
        if offset:
            if md_arbiter:
                # Metastiability detection Arbiter
                gateDelayPos, gateDelayNeg = puf['arbiter'][0], -puf['arbiter'][1]
            else:
                # normal NAND arbiter
                gateDelayPos = gateDelayNeg = (puf['arbiter'][0] - puf['arbiter'][1])
        else:
            # ideal arbiter
            gateDelayPos = gateDelayNeg = 0

        # generate response
        md_buffer = np.ones((num, path_k))
        md_buffer[delayDiff >= gateDelayPos] = -1
        md_buffer[delayDiff <= gateDelayNeg] = 1

        # XOR operation
        resp_xor = np.prod(md_buffer, axis=1)  # 0: unstable; -1: resp=1; 1: resp=0

        # MD arbiter is enabled, output -1,1,0; 0 is unstable
        if offset and md_arbiter:
            return resp_xor.astype(np.int8)

        # MD arbiter is disable, output 1,0
        else:
            resp_xor[resp_xor == 0] = []  # MD arbiter is disabled, output 1,0
            resp_xor[resp_xor == 1] = 0
            resp_xor[resp_xor == -1] = 1
            return resp_xor.astype(np.int8)

    @classmethod
    def gen_resp(cls, puf, C, noise=0, offset=False, md_arbiter=False):
        '''Generate response according to PUF parameters and OI table
           puf: a dictionary containing two key-values.
                1.puf['tab'] is OI_PUF table information
                2.puf['par'] is the delay information of OI_PUF
                3.puf['arbiter'] is the delay information of nand gate in arbiter
            C: challenges
            offset == True: Arbiter has delay offset, used to evaluate randomness
            md_arbiter == True: Metastiability Detection Arbiter is used
        '''
        tab_onehot = cls.tab2onehot(puf['tab'])
        puf_linerHot = cls.get_linear_matrix(tab_onehot, C)
        resp_xor = cls.gen_resp_fast(puf, C, puf_linerHot, noise, offset, md_arbiter)

        return resp_xor

    @classmethod
    def tab2onehot(cls, tab):
        '''Obtain the onehot matrix with respect to OI-table. The returned value of this
        function can be sent to the get_linear_matrix() method for computing linear matrix'''
        stage_n = tab.shape[1]
        path_k = tab.shape[2]
        tab_onehot = np.zeros([2, stage_n, path_k, path_k]).astype(np.int8)  # used to store onehot-form table
        offset = np.arange(path_k) * path_k  # generate offset used for computing onehot code

        for i in range(stage_n):
            onehot0 = np.array([[0] * path_k] * path_k)  # create a kxk matrix used to store onehot code
            onehot1 = np.array([[0] * path_k] * path_k)  # create a kxk matrix used to store onehot code

            tab0 = tab[0, i, :]  # obtain tab data
            tab1 = tab[1, i, :]  # obtain tab data

            onehot0.flat[offset + tab0] = 1  # get the onehot code
            onehot1.flat[offset + tab1] = 1  # get the onehot code

            tab_onehot[0, i, :, :] = onehot0.T
            tab_onehot[1, i, :, :] = onehot1.T

        return tab_onehot

    @classmethod
    def get_linear_matrix(cls, tab_onehot, C):
        '''Core processing method. Compute the matrixes used for linear operation.
        Note that: the linear matrix varies according to different challenge'''
        stage_n = C.shape[1]
        m = C.shape[0]  # number of challenge
        path_k = tab_onehot.shape[-1]
        parityMat = np.zeros((m, stage_n, path_k, path_k), dtype=np.int8)  # create empty matrix
        parityMat[:, stage_n - 1, :, :] = np.identity(path_k)  # the final matrix is a identity vector
        for i in range(stage_n - 2, -1, -1):
            parityMat[:, i, :, :] = np.matmul(tab_onehot[C[:, i + 1], i + 1, :, :], \
                                              parityMat[:, i + 1, :, :])  # multi matrix multiplication

        return parityMat


class xor_puf(puf_basic):
    var = 1
    type = 'XORPUF'

    def __init__(self, processe_var=1):
        pass
        # self.var = processe_var # stdandard deviation of normal MUX

    def read_puf(self, file):
        puf = np.load(file, allow_pickle=True).items()
        return puf

    @classmethod
    def gen_new_puf(cls, chal_bits, path_k, average_delay=4):
        stage_n = chal_bits
        puf = {}
        puf['par'] = np.random.normal(0, cls.var, [2, stage_n, path_k])
        puf['type'] = cls.type
        return puf

    @staticmethod
    def get_linear_vector(C):
        stage_n = C.shape[1]
        m = C.shape[0]

        chal = 1 - 2 * C

        parityVec = np.ones((m, stage_n), dtype=np.int8)
        for i in range(stage_n - 2, -1, -1):
            parityVec[:, i] = parityVec[:, i + 1] * chal[:, i + 1]

        return parityVec

    @classmethod
    def gen_resp(cls, puf, C, noise=0, offset=0):
        '''puf[par]: a '2 x stage_n x path_k' array'''

        puf_par = puf['par']
        stage_n = puf_par.shape[-2]
        path_k = puf_par.shape[-1]
        num = C.shape[0]  # number of challenges

        linear_vec = cls.get_linear_vector(C)  # transfer challenge for linear operation
        linear_vec = linear_vec.reshape(num, stage_n, 1)  # reshape for multi matrix multiply

        delay_par = np.zeros((num, stage_n))
        delayDiff = np.zeros((num, path_k))

        for j in range(path_k):
            for i in range(stage_n):
                delay_par[:, i] = puf_par[C[:, i], i, j]  # select the delay parameter

            tmp = delay_par.reshape(num, 1, stage_n)  # reshape for multiple matrix multiplication
            delayDiff[:, j:j + 1] = np.matmul(tmp, linear_vec).reshape(num, 1)  # sum of delay difference

        # add noise
        delayNoise = np.random.normal(0, cls.var * noise * (stage_n ** (0.5)), (num, path_k))
        delayDiff = delayDiff + delayNoise  # add noise

        # arbiter
        delayDiff[delayDiff >= 0] = 1
        delayDiff[delayDiff < 0] = 0

        # XOR operation
        resp_xor = np.sum(delayDiff, axis=1) % 2  # obtain the XOR response

        return resp_xor.astype(np.int8)

    @classmethod
    def test(cls, xor_num=1, chal_bits=64, chal_numb=100_000):
        print('XOR PUF Test: chal_number = %d, chal_bits= %d, xor_num = %d' \
              % (chal_numb, chal_bits, xor_num))

        chal = np.random.randint(0, 2, size=[chal_numb, chal_bits])
        puf = {}
        resp = {}
        rand = np.zeros(20)
        for i in range(20):
            puf[i] = cls.gen_new_puf(chal_bits, xor_num)
            resp[i] = cls.gen_resp(puf[i], chal)
            rand[i] = np.sum(resp[i]) / chal_numb * 100
            print(rand[i])

        print('Rand=(%.2f, %.2f), chal_bits=%d, xor_num=%d' \
              % (np.mean(rand), np.std(rand), chal_bits, xor_num))


if __name__ == "__main__":

    for k in [5, 6, 7]:
        for n in [64, 128]:
            crps, puf = oi_puf.gen_CRPs_PUF(n, k, 10_000)

