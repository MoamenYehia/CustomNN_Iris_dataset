import torch 
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split 
from sklearn.datasets import load_iris
import torch.nn as nn
import torch.optim as optim


dataset=load_iris()

X_raw=dataset.data
y_raw=dataset.target


# Split the dataset into training and validation sets 
X_train, X_val, y_train, y_val = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)


# convert numpy arrauys to torch tensors

X_train_tensor=torch.tensor(X_train, dtype=torch.float32)
y_train_tensor=torch.tensor(y_train, dtype=torch.float32)
X_val_tensor=torch.tensor(X_val, dtype=torch.float32)
y_val_tensor=torch.tensor(y_val, dtype=torch.float32)


# Creating TensorDataset and DataLoader for training and validation sets

train_dataset=TensorDataset(X_train_tensor, y_train_tensor)
val_dataset=TensorDataset(X_val_tensor, y_val_tensor)

# Loading the training and validation datasets using DataLoader

train_loader=DataLoader(train_dataset, batch_size=16 , shuffle=True)
val_loader=DataLoader(val_dataset, batch_size=16 , shuffle=False)


# Creating Neural Network Model

model=nn.Sequential(

#Hidden layer takes 4 inputs
nn.Linear(in_features=4 , out_features=16), 
nn.ReLU(),
#Output layer takes 16 inputs and produces 3 outputs
nn.Linear(in_features=16 , out_features=3))

# Loss Function as a refernce 

criterion=nn.CrossEntropyLoss()

# Optimizer as a reference

optimizer=optim.SGD(model.parameters(), lr = 0.01 )


# Main Loop 

num_epochs=20

for epoch in range(num_epochs):
    model.train()
    training_loss=0.0
    for features , labels in train_loader:
        optimizer.zero_grad()
        outputs=model(features)
        loss=criterion(outputs, labels.long())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        training_loss+=loss.item() 


        # Validation loop

        model.eval()
        val_loss=0.0
        
        with torch.no_grad():
            for features, labels in val_loader:
                outputs=model(features)
                loss=criterion(outputs, labels.long())
                val_loss+=loss.item()
                pass

    mean_train_loss=training_loss/len(train_loader)
    mean_val_loss=val_loss/len(val_loader)

    print(f"Epoch {epoch+1:03d} | Training Loss: {mean_train_loss:.6f} | Validation Loss: {mean_val_loss:.6f}")


