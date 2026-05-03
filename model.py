import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class FakeNewsClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int = 2, dropout: float = 0.3):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # Use [CLS] token representation
        pooled = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)

        return loss, logits

    def save(self, path: str):
        torch.save(self.state_dict(), path)
        self.encoder.config.save_pretrained(path)

    @classmethod
    def load(cls, path: str, model_name: str, num_labels: int = 2):
        model = cls(model_name, num_labels)
        state = torch.load(f"{path}/model.pt", map_location="cpu")
        model.load_state_dict(state)
        return model
