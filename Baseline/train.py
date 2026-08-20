import sys
sys.path.append('/Users/bub/projects/sensor_context_encoder_challenge')
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from tqdm import tqdm
import os
from Baseline.CNN import SensorEncoder
from Data.load_data import train_loader, val_loader

# Create checkpoint directory
os.makedirs('checkpoints', exist_ok=True)

# Device (CPU or GPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Instantiate model
encoder = SensorEncoder().to(device)
head = nn.Linear(128, 6).to(device)

# Loss and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=0.001)

# Training loop
max_epochs = 50
best_val_f1 = 0

for epoch in tqdm(range(max_epochs), desc='Epochs'):
    # Training phase
    for batch_data, batch_labels in tqdm(train_loader, desc='Training', leave=False):
        batch_data = batch_data.to(device).float()
        batch_labels = (batch_labels.to(device) - 1).long()

        fwd_pass = encoder(batch_data)
        output = head(fwd_pass)
        loss = loss_fn(output, batch_labels)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # Validation phase
    val_predictions = []
    val_labels_list = []

    with torch.no_grad():
        for batch_data, batch_labels in tqdm(val_loader, desc='Validation', leave=False):
            batch_data = batch_data.to(device).float()
            batch_labels = (batch_labels.to(device) - 1).long()

            fwd_val_pass = encoder(batch_data)
            output = head(fwd_val_pass)
            predictions = torch.argmax(output, dim=1)

            val_predictions.append(predictions.cpu())
            val_labels_list.append(batch_labels.cpu())

    # Compute F1
    val_predictions = torch.cat(val_predictions).numpy()
    val_labels_list = torch.cat(val_labels_list).numpy()
    val_f1 = f1_score(val_labels_list, val_predictions, average='macro')

    # Save checkpoint if improved
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save({
            'encoder': encoder.state_dict(),
            'head': head.state_dict(),
            'epoch': epoch,
            'val_f1': val_f1
        }, 'checkpoints/direct_classifier_best.pt')
        tqdm.write(f"✓ Saved checkpoint at epoch {epoch}, val_f1={val_f1:.4f}")

print(f"\nTraining complete. Best val_f1: {best_val_f1:.4f}")
