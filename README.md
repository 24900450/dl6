# dl6
```python
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, target_size ,embedding_dim=50, hidden_dim=100):
      super(BiLSTMTagger, self).__init__()
      self.embedding = nn.Embedding(vocab_size, embedding_dim)
      self.dropout = nn.Dropout(0.2)
      self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
      self.fc = nn.Linear(hidden_dim * 2, target_size)


    def forward(self, input_ids):
        x=self.embedding(input_ids)
        x=self.dropout(x)
        x,_=self.lstm(x)
        x=self.fc(x)
        return x

# Training and Evaluation Functions
def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
    train_losses, val_losses = [], []
    for epoch in range(epochs):
      model.train()
      train_loss = 0
      for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        outputs = model(input_ids)
        loss = loss_fn(outputs.view(-1, len(tag2idx)), labels.view(-1))
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
      train_losses.append(train_loss)

      model.eval()
      val_loss = 0
      with torch.no_grad():
        for batch in test_loader:
          input_ids = batch["input_ids"].to(device)
          labels = batch["labels"].to(device)
          outputs = model(input_ids)
          loss = loss_fn(outputs.view(-1, len(tag2idx)), labels.view(-1))
          val_loss += loss.item()
      val_losses.append(val_loss)
      print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    return train_losses, val_losses



```
