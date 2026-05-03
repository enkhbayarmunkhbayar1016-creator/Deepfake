import re
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import pandas as pd
from config import Config


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class FakeNewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_and_prepare_data(config: Config, tokenizer: AutoTokenizer):
    dataset = load_dataset(config.dataset_name)

    def get_texts_and_labels(split):
        df = dataset[split].to_pandas()
        df = df.dropna(subset=[config.text_column, config.label_column])
        df[config.text_column] = df[config.text_column].apply(clean_text)
        df = df[df[config.text_column].str.len() > 10]
        texts = df[config.text_column].tolist()
        labels = df[config.label_column].astype(int).tolist()
        return texts, labels

    train_texts, train_labels = get_texts_and_labels(config.train_split)
    val_texts, val_labels = get_texts_and_labels(config.val_split)
    test_texts, test_labels = get_texts_and_labels(config.test_split)

    def tokenize(texts):
        return tokenizer(
            texts,
            max_length=config.max_length,
            padding="max_length",
            truncation=True,
        )

    train_enc = tokenize(train_texts)
    val_enc = tokenize(val_texts)
    test_enc = tokenize(test_texts)

    train_dataset = FakeNewsDataset(train_enc, train_labels)
    val_dataset = FakeNewsDataset(val_enc, val_labels)
    test_dataset = FakeNewsDataset(test_enc, test_labels)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.dataloader_num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.eval_batch_size, shuffle=False,
        num_workers=config.dataloader_num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.eval_batch_size, shuffle=False,
        num_workers=config.dataloader_num_workers, pin_memory=True,
    )

    print(f"Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Test: {len(test_dataset):,}")
    label_counts = pd.Series(train_labels).value_counts()
    print(f"Train labels — REAL: {label_counts.get(0, 0):,} | FAKE: {label_counts.get(1, 0):,}")

    return train_loader, val_loader, test_loader
