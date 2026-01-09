import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

DATA_PATH = "dataset"
labels = os.listdir(DATA_PATH)

X = []
y = []

# Load data
for label in labels:
    files = os.listdir(f"{DATA_PATH}/{label}")
    for f in files:
        data = np.loadtxt(f"{DATA_PATH}/{label}/{f}", delimiter=",")

        # Normalize landmarks relative to wrist (landmark 0)
        base_x, base_y = data[0], data[1]
        norm_data = []
        for i in range(0, len(data), 2):
            norm_data.append(data[i] - base_x)
            norm_data.append(data[i+1] - base_y)

        X.append(norm_data)
        y.append(label)

X = np.array(X)
y = np.array(y)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train RandomForest
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# Accuracy
acc = model.score(X_test, y_test)
print("Model Accuracy:", acc)

# Save
with open("hand_sign_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Improved model saved as hand_sign_model.pkl")
