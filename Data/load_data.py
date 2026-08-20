import numpy as np 
import os
import torch
from torch.utils.data import Dataset
######################## loading train data

from pathlib import Path

# all the signals(inputs)
signal_names = [
    'total_acc_x',
    'total_acc_y',
    'total_acc_z',
    'body_acc_x',
    'body_acc_y',
    'body_acc_z',
    'body_gyro_x',
    'body_gyro_y',
    'body_gyro_z'
]


train_data = []
#loop over all files and add to an array
for i in signal_names:
    temp = np.loadtxt(f"/Users/bub/projects/sensor_context_encoder_challenge/Data/human+activity+recognition+using+smartphones/UCI HAR Dataset/train/Inertial Signals/{i}_train.txt")
    train_data.append(temp)

#convert into one array
train_data = np.stack(train_data, axis = 1)

# the shape represents [number_windows, num of channels of input data, num of elements per subarray for input data (represents time sampled)]
print(train_data.shape)

#############

############ Loading Test Data

test_data = []
#loop over all files and add to an array
for i in signal_names:
    temp = np.loadtxt(f"/Users/bub/projects/sensor_context_encoder_challenge/Data/human+activity+recognition+using+smartphones/UCI HAR Dataset/test/Inertial Signals/{i}_test.txt")
    test_data.append(temp)

#convert into one array
test_data = np.stack(test_data, axis = 1)

# the shape represents [number_windows, num of channels of input data, num of elements per subarray for input data (represents time sampled)]
print(test_data.shape)


####################


############### Loading truth labels and data to help splitting

# loading truth label for each window for each action for train and test
y_train = np.loadtxt('/Users/bub/projects/sensor_context_encoder_challenge/Data/human+activity+recognition+using+smartphones/UCI HAR Dataset/train/y_train.txt').astype(int)
y_test = np.loadtxt('/Users/bub/projects/sensor_context_encoder_challenge/Data/human+activity+recognition+using+smartphones/UCI HAR Dataset/test/y_test.txt').astype(int)

print(y_train)


# which person is the data from???
person_train = np.loadtxt('/Users/bub/projects/sensor_context_encoder_challenge/Data/human+activity+recognition+using+smartphones/UCI HAR Dataset/train/subject_train.txt').astype(int)
person_test = np.loadtxt('/Users/bub/projects/sensor_context_encoder_challenge/Data/human+activity+recognition+using+smartphones/UCI HAR Dataset/test/subject_test.txt').astype(int)
print(person_train.shape)
###################

# create train/validation splits
val_subjects = [25,26,27,28]
val_mask = np.isin(person_train, val_subjects)

train_mask = ~val_mask


# train and eval sensor data
X_train_final = train_data[train_mask]
X_val = train_data[val_mask]

# train and eval labels
y_train_final = y_train[train_mask]
y_val = y_train[val_mask]

# subject ids
subject_train_final = person_train[train_mask]
subject_val = person_train[val_mask]


mean = X_train_final.mean(axis=(0, 2), keepdims=True)
std = X_train_final.std(axis=(0, 2), keepdims=True)

# Normalize train and validation sensor data and test
X_train_final = (X_train_final - mean) / std
X_val = (X_val - mean) / std
X_test = (test_data - mean) / std


class HAR_Dataset(Dataset):
    def __init__(self, data, labels):
        # constructor to create new isntance
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self,idx):
        # returns one item at index idx
        return self.data[idx], self.labels[idx]

train_dataset = HAR_Dataset(X_train_final, y_train_final)
val_dataset = HAR_Dataset(X_val, y_val)
test_dataset = HAR_Dataset(X_test, y_test)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=32)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32)