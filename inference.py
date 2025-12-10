import torch
from train import LSTMLanguageModel, MODEL_PATH
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODEL_PATH, map_location=device)
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

model = LSTMLanguageModel(len(stoi)).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()

PAD_IDX = stoi["<pad>"]


def generate_text(prompt, max_words=5):
    tokens = prompt.split()
    encoded = [stoi.get(w, stoi["<unk>"]) for w in tokens]

    for _ in range(max_words):
        x = torch.tensor([encoded]).to(device)
        lengths = torch.tensor([len(encoded)])

        with torch.no_grad():
            logits = model(x, lengths)
            next_token = logits.argmax(1).item()

        encoded.append(next_token)
        tokens.append(itos[next_token])

    return " ".join(tokens)


# Examples
print(generate_text("deep"))
print(generate_text("deep learning"))
print(generate_text("machine learning"))
print(generate_text("deep neural"))
