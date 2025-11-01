import pypuf.io
import pypuf.attack
import numpy as np


i = "XXX"
j = "XXX"

chal_numb = 190_000

root_file_path = f'XXX'
crp_file_path = f'XXX'

dat = np.load(crp_file_path)

chal = dat[0:chal_numb, 0:-1]
resp = dat[0:chal_numb, -1]

chal = 2 * chal - 1
resp = 2 * resp - 1

batch_size = int(chal_numb / 100)

crps = pypuf.io.ChallengeResponseSet(chal, resp.astype(np.float))

attack = pypuf.attack.LRAttack2021(crps, seed=3, k=5, bs=batch_size, lr=0.001, epochs=200)

attack.fit()

model = attack.fit
