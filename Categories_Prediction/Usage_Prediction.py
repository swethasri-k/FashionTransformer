import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from collections import Counter
import pickle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device: "+str(device))  

# Load the data from filterted_data csv file
data = pd.read_csv('filtered_data.csv')

# Loading Features and Labels of images ids in the csv file
X = []
Y = []
missing_ids = [] #there is chance of non existence for some of the image ids in images features folder so just for sake of knowing add them to the list

for _, row in data.iterrows():
    image_id = row['id']
    feature_path = f"/data/nagendrav/DataSet/CLIPFeatures/{image_id}.npy" #path where extracted features of image were stored

    if os.path.exists(feature_path):
        feature = np.load(feature_path)
        feature = feature.flatten()
        X.append(feature)
        Y.append(row['usage'])
    else:
        missing_ids.append(image_id)

print(f"Skipped {len(missing_ids)} items due to missing feature files.")

# convert features and labels to the numpy arrays
X = np.array(X, dtype=np.float32)
y = np.array(Y)
print("Feature shape:", X.shape)

# 1 class contains only one sample removing them
class_counts = Counter(y)
classes_to_keep = [cls for cls, count in class_counts.items() if count > 1]

mask = [label in classes_to_keep for label in y]
X = X[mask]
y = y[mask]

print("Filtered class distribution:", Counter(y))

# As the labels contained are string type using label encoder so that model is compatible to train
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Applying standard scaler to normalize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# In the data some of the classes are very less in count so applying SMOTE to increase the count (Data augmentation)
original_dist = Counter(y_encoded)
strategy = {cls: 100 for cls, count in original_dist.items() if count < 100}

print("Original class distribution:", original_dist)
print("Custom SMOTE strategy:", strategy)

smote = SMOTE(random_state=42, k_neighbors=2, sampling_strategy=strategy)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y_encoded)
print("Resampled class distribution:", Counter(y_resampled))

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Convert to torch tensors
X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.long).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.long).to(device)

train_data= torch.utils.data.TensorDataset(X_train, y_train)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)

# Define MLP model
class MLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.model(x)

input_size = X.shape[1]
num_classes = len(label_encoder.classes_)
model = MLP(input_size, num_classes).to(device)

#using Cross Entropy loss for the problem
criterion = nn.CrossEntropyLoss()
#using adam optimizer and learning rate of 0.001 and weight decay to control the overfitting
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

# Defining early stopping criterion thresholds
low_loss_threshold = 0.01
low_loss_patience = 3
increase_patience = 5
consecutive_low_loss = 0
consecutive_increase = 0
prev_loss = float('inf')

#traing the model 
num_epochs = 50
model.train()
for epoch in range(num_epochs):
    epoch_loss = 0.0
    for batch_X, batch_y in train_loader:
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Avg Loss: {avg_loss:.4f}")

    if avg_loss < low_loss_threshold:
        consecutive_low_loss += 1
    else:
        consecutive_low_loss = 0

    if avg_loss > prev_loss:
        consecutive_increase += 1
    else:
        consecutive_increase = 0

    prev_loss = avg_loss

    if consecutive_low_loss >= low_loss_patience:
        print(f"Early stopping beacause Low loss is observed")
        break
    if consecutive_increase >= increase_patience:
        print(f"Early stopping because Loss is increasing")
        break

#evaluating the model performance

model.eval()
target_names = [str(cls) for cls in label_encoder.classes_]

torch.set_grad_enabled(False)

outputs = model(X_test)
v, predicted = torch.max(outputs, 1)
print("\nTest Report:")
print(classification_report(y_test.cpu(), predicted.cpu(), target_names=target_names, zero_division=0))

outputs = model(X_train)
v, predicted = torch.max(outputs, 1)
print("\nTest Report:")
print(classification_report(y_train.cpu(), predicted.cpu(), target_names=target_names, zero_division=0))

# Saving the model , label encoder and scaler parameters for future use
torch.save(model.state_dict(), "19_clip_mlp_model.pth")
f = open('19_clip_label_encoder.pkl', 'wb')
pickle.dump(label_encoder, f)
f.close()

f = open('19_clip_scaler.pkl', 'wb')
pickle.dump(scaler, f)
f.close()


