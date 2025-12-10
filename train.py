import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from collections import Counter


EMBED_DIM = 64
HIDDEN_DIM = 128
BATCH_SIZE = 2
EPOCHS = 200
LR = 1e-2
MODEL_PATH = "lstm_lm.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sentences = [
    "deep learning is fun",
    "deep learning is powerful",
    "machine learning is fun",
    "machine learning is useful",
    "deep neural networks learn representations",
]
tokens = []
for s in sentences:
    tokens.extend(s.split())

vocab = ["<pad>", "<unk>"] + sorted(set(tokens))
stoi = {w: i for i, w in enumerate(vocab)}
itos = {i: w for w, i in stoi.items()}


def encode(sentence):
    return [stoi.get(w, stoi["<unk>"]) for w in sentence.split()]


encoded_sentences = [encode(s) for s in sentences]


def make_sequences(encoded):
    data = []
    for seq in encoded:
        for i in range(1, len(seq)):
            data.append((seq[:i], seq[i]))
    return data


data = make_sequences(encoded_sentences)


def collate(batch):
    inputs, targets = zip(*batch)
    lengths = [len(x) for x in inputs]
    max_len = max(lengths)

    padded = []
    for seq in inputs:
        padded.append(seq + [stoi["<pad>"]] * (max_len - len(seq)))

    return (
        torch.tensor(padded),
        torch.tensor(targets),
        torch.tensor(lengths),
    )


loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=stoi["<pad>"])
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_DIM, batch_first=True)
        self.fc = nn.Linear(HIDDEN_DIM, vocab_size)

    def forward(self, x, lengths):
        emb = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, (h, c) = self.lstm(packed)
        return self.fc(h[-1])


model = LSTMLanguageModel(len(vocab)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

if __name__ == "__main__":
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0

        for x, y, lengths in loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()

            total_loss += loss.item()

        ppl = math.exp(total_loss / len(loader))
        if epoch % 20 == 0:
            print(f"Epoch {epoch} | Loss {total_loss:.4f} | Perplexity {ppl:.2f}")

    torch.save({"model": model.state_dict(), "stoi": stoi, "itos": itos}, MODEL_PATH)

    print("Training complete ✅")
