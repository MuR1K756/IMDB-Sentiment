"""Обучение простой RNN на IMDB и классификация англоязычных отзывов."""

import argparse
from collections import Counter
import gzip
import html
from pathlib import Path
import random
import re
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent
IMDB = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
GLOVE = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
         "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz")
MAX_LENGTH = 200
PAD, UNKNOWN = 0, 1


def fetch(url):
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    dest = directory / url.rsplit("/", 1)[1]
    if not dest.exists():
        print(f"Загрузка {dest.name}...", flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            path = Path(temp.name)
        try:
            urlretrieve(url, path)
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)
    return dest


def tokenize(text):
    clean = re.sub(r"<[^>]*>", " ", html.unescape(text)).lower().replace("’", "'")
    return re.findall(r"[a-z]+(?:'[a-z]+)*|[!?]", clean)


def read_imdb(path, limit, seed):
    groups = {(split, label): [] for split in ("train", "test") for label in (0, 1)}
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            match = re.fullmatch(r"aclImdb/(train|test)/(neg|pos)/\d+_\d+\.txt", item.name)
            if match and item.isfile():
                split, sentiment = match.groups()
                label = int(sentiment == "pos")
                groups[split, label].append(archive.extractfile(item).read())
    train, valid, test = [], [], []
    rng = random.Random(seed)
    for (split, label), rows in groups.items():
        rng.shuffle(rows)
        if limit:
            rows = rows[:limit]
        if len(rows) < 2:
            raise ValueError(f"Недостаточно данных в группе {split}/{label}")
        cutoff = max(1, len(rows) // 10)
        for index, raw in enumerate(rows):
            target = test if split == "test" else valid if index < cutoff else train
            target.append((tokenize(raw.decode("utf-8"))[-MAX_LENGTH:], label))
    return train, valid, test


def encode(tokens, vocab):
    return torch.tensor([vocab.get(word, UNKNOWN) for word in tokens[-MAX_LENGTH:]] or [UNKNOWN])


def embeddings(path, vocab):
    weights = torch.randn(len(vocab) + 2, 50) * 0.1
    weights[PAD].zero_()
    matched = 0
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            word, _, values = line.rstrip().partition(" ")
            if word in vocab:
                weights[vocab[word]] = torch.tensor([float(x) for x in values.split()])
                matched += 1
    if not matched:
        raise ValueError("В файле GloVe не найдены слова из словаря IMDB.")
    print(f"GloVe: найдены векторы для {matched} из {len(vocab)} слов.", flush=True)
    return weights


class SentimentRNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 50, padding_idx=PAD)
        self.rnn = nn.RNN(50, 48, batch_first=True)
        self.output = nn.Linear(48, 1)

    def forward(self, ids):
        states, _ = self.rnn(self.embedding(ids))
        mask = ids.ne(PAD).unsqueeze(-1)
        pooled = (states * mask).sum(1) / mask.sum(1)
        return self.output(pooled).squeeze(-1)


def batch(rows):
    ids, labels = zip(*rows)
    return pad_sequence(ids, batch_first=True, padding_value=PAD), torch.tensor(labels).float()


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    correct = sum((model(ids).ge(0) == labels).sum().item() for ids, labels in loader)
    return correct / len(loader.dataset)


def train(args):
    torch.manual_seed(args.seed)
    rows, valid, test = read_imdb(args.imdb or fetch(IMDB), args.limit, args.seed)
    counts = Counter(word for words, _ in rows for word in words)
    vocab = {word: i for i, (word, _) in enumerate(counts.most_common(20000), start=2)}
    model = SentimentRNN(len(vocab) + 2)
    model.embedding = nn.Embedding.from_pretrained(
        embeddings(args.glove or fetch(GLOVE), vocab), freeze=False, padding_idx=PAD)

    def loader(data, shuffle=False):
        encoded = [(encode(words, vocab), label) for words, label in data]
        return DataLoader(encoded, batch_size=64, shuffle=shuffle, collate_fn=batch)

    training, validation, testing = loader(rows, True), loader(valid), loader(test)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids, labels in training:
            optimizer.zero_grad()
            loss_fn(model(ids), labels).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = accuracy(model, validation)
        print(f"Эпоха {epoch}: точность на валидации {score:.1%}", flush=True)
        if score > best:
            torch.save({"vocab": vocab, "state": model.state_dict()}, args.model)
            best = score
    model.load_state_dict(torch.load(args.model, weights_only=True)["state"])
    print(f"Точность на тестовой выборке ({len(test)} отзывов): {accuracy(model, testing):.1%}")


def load_model(path=ROOT / "sentiment.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    model = SentimentRNN(len(vocab) + 2)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, vocab


@torch.no_grad()
def classify(model, vocab, text):
    words = tokenize(text)
    if not words or not any(word in vocab for word in words[-MAX_LENGTH:]):
        raise ValueError("Введите отзыв на английском с известными модели словами.")
    return model(encode(words, vocab).unsqueeze(0)).sigmoid().item()


def predict(args):
    model, vocab = load_model(args.model)
    probability = classify(model, vocab, args.text)
    print("Тональность:", "положительная" if probability >= 0.5 else "отрицательная")
    print(f"Оценка модели для положительного класса: {probability:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    training = commands.add_parser("train", help="Обучить модель")
    training.add_argument("--epochs", type=int, default=5)
    training.add_argument("--limit", type=int, help="Лимит отзывов на класс в каждом разделе")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--imdb", type=Path)
    training.add_argument("--glove", type=Path)
    prediction = commands.add_parser("predict", help="Проверить отзыв")
    prediction.add_argument("text", help="Отзыв на английском")
    for command in (training, prediction):
        command.add_argument("--model", type=Path, default=ROOT / "sentiment.pt")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command is None:
        from gui import launch
        launch()
    elif args.command == "train":
        if args.epochs < 1 or (args.limit is not None and args.limit < 2):
            parser.error("--epochs должен быть ≥ 1, --limit должен быть ≥ 2.")
        train(args)
    elif args.model.is_file():
        predict(args)
    else:
        parser.error("Файл модели отсутствует. Сначала выполните команду train.")


if __name__ == "__main__":
    main()
