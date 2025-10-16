import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
# 2. Definición del Modelo
# =========================================================
class HybridRNNRUL(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, num_layers=1, feature_dim=0):
        super(HybridRNNRUL, self).__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim + feature_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, seq, features=None):
        _, h = self.rnn(seq)
        h = h[-1]  # último hidden state
        if features is not None and features.shape[1] > 0:
            x = torch.cat((h, features), dim=1)
        else:
            x = h
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        out = self.fc3(x)
        return out
    
def train_model(cycles_df, meta_df=None, imp_df=None, seq_len=200,
                batch_size=32, epochs=50, lr=1e-3, feature_dim=0):

    dataset = BatteryDataset(cycles_df, meta_df, imp_df, seq_len)
    train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2, random_state=42)
    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = HybridRNNRUL(input_dim=3, hidden_dim=64, num_layers=1, feature_dim=feature_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for seq, feats, label in train_loader:
            optimizer.zero_grad()
            pred = model(seq, feats)
            loss = criterion(pred.squeeze(), label.squeeze())
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for seq, feats, label in val_loader:
                pred = model(seq, feats)
                loss = criterion(pred.squeeze(), label.squeeze())
                val_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")

    return model