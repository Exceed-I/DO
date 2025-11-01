import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense, Dropout

i = "DOPUF_64"
PUFbit = 65

CH = np.load("XXX")
RSP = np.load(f"XXX")
RSP = RSP.reshape(199999,)

CH_train, CH_test, RSP_train, RSP_test = train_test_split(
    CH, RSP, train_size=180000, test_size=19999, random_state=0, stratify=RSP
)

model = Sequential()

model.add(Dense(128, input_dim=PUFbit, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))

model.add(Dense(1, activation='sigmoid'))

model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

history = model.fit(
    CH_train, RSP_train,
    validation_split=0.1,
    epochs=100,
    batch_size=64,
    verbose=1
)

_, accuracy = model.evaluate(CH_test, RSP_test)
print('Accuracy: %.4f' % accuracy)