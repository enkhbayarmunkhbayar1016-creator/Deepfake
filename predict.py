import torch
from transformers import AutoTokenizer
from model import FakeNewsClassifier
from data_loader import clean_text
from config import Config

LABEL_MAP = {0: "REAL", 1: "FAKE"}


class FakeNewsPredictor:
    def __init__(self, model_path: str, model_name: str, device: str = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = FakeNewsClassifier(model_name, num_labels=2)
        state = torch.load(f"{model_path}/model.pt", map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.max_length = 512

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        texts = [clean_text(t) for t in texts]
        enc = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.device)

        _, logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)

        return [
            {
                "label": LABEL_MAP[int(pred)],
                "confidence": float(probs[i][pred]),
                "real_prob": float(probs[i][0]),
                "fake_prob": float(probs[i][1]),
            }
            for i, pred in enumerate(preds)
        ]

    def predict_one(self, text: str) -> dict:
        return self.predict([text])[0]
