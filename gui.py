"""Графический интерфейс анализа тональности отзывов."""

import tkinter as tk
from tkinter import ttk, messagebox

import torch

import sentiment
from gui_common import BG, WHITE, INK, MUTED, ACCENT, configure, header, label, TrainingDialog

POSITIVE = "I loved this film. The acting was wonderful."
NEGATIVE = "This movie was boring and awful. I hated it."


class SentimentApp:
    def __init__(self, root):
        self.root = root
        configure(root, "Сентимент-анализ • IMDB")
        root.geometry("1000x660")
        root.minsize(830, 590)
        self.model = None
        self.vocab = None
        self.status = tk.StringVar(value="Введите англоязычный отзыв о фильме.")
        header(root, "Анализ тональности отзывов", "Рекуррентная нейронная сеть  /  IMDB + GloVe")
        body = tk.Frame(root, bg=BG, padx=25, pady=21)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3, uniform="content")
        body.columnconfigure(1, weight=2, uniform="content")
        body.rowconfigure(0, weight=1)
        input_card = tk.Frame(body, bg=WHITE, padx=20, pady=20)
        input_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        label(input_card, "Текст отзыва", size=17, bold=True).pack(anchor="w")
        label(input_card, "Введите любой отзыв о фильме на английском.", fg=MUTED).pack(
            anchor="w", pady=(3, 12))
        textarea = tk.Frame(input_card, bg="#d6e0e6", padx=1, pady=1)
        textarea.pack(fill="both", expand=True)
        self.review = tk.Text(textarea, height=7, wrap="word", font=("Segoe UI", 13),
                              bg="#f8fafc", fg=INK, insertbackground=INK, relief="flat",
                              padx=12, pady=12, undo=True)
        scrollbar = ttk.Scrollbar(textarea, command=self.review.yview)
        self.review.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.review.pack(side="left", fill="both", expand=True)
        examples = tk.Frame(input_card, bg=WHITE)
        examples.pack(fill="x", pady=(12, 9))
        ttk.Button(examples, text="Положительный пример",
                   command=lambda: self.set_review(POSITIVE)).pack(side="left", padx=(0, 6))
        ttk.Button(examples, text="Отрицательный пример",
                   command=lambda: self.set_review(NEGATIVE)).pack(side="left")
        buttons = tk.Frame(input_card, bg=WHITE)
        buttons.pack(fill="x", pady=(5, 0))
        ttk.Button(buttons, text="Определить тональность", style="Accent.TButton",
                   command=self.analyze).pack(side="left", fill="x", expand=True)
        ttk.Button(buttons, text="Очистить", command=self.clear).pack(side="right", padx=(8, 0))
        self.review.bind("<Control-Return>", lambda event: self.analyze())
        self.review.bind("<<Modified>>", self.changed)
        self.review.edit_modified(False)

        result = tk.Frame(body, bg=WHITE, padx=22, pady=22)
        result.grid(row=0, column=1, sticky="nsew")
        label(result, "Результат анализа", size=17, bold=True).pack(anchor="w")
        self.result = label(result, "Ожидает ввода", size=19, bold=True, fg=MUTED,
                            wraplength=265, justify="left")
        self.result.pack(anchor="w", pady=(24, 5))
        self.score = label(result, "—", size=36, bold=True)
        self.score.pack(anchor="w")
        label(result, "Оценка положительного класса", size=10, fg=MUTED).pack(anchor="w")
        self.meter = tk.Canvas(result, height=14, bg="#e1e9ed", highlightthickness=0)
        self.meter.pack(fill="x", pady=(12, 6))
        self.probability = None
        self.meter.bind("<Configure>", lambda event: self.draw_meter())
        endpoints = tk.Frame(result, bg=WHITE)
        endpoints.pack(fill="x")
        label(endpoints, "0%  негативный", size=9, fg=MUTED).pack(side="left")
        label(endpoints, "позитивный  100%", size=9, fg=MUTED).pack(side="right")
        self.description = label(result, "Модель определит один из двух классов.",
                                 fg=MUTED, wraplength=265, justify="left")
        self.description.pack(anchor="w", pady=(17, 8))
        ttk.Button(result, text="Обучить модель заново", command=self.train).pack(
            side="bottom", fill="x")
        bottom = tk.Frame(root, bg=BG, padx=28)
        bottom.pack(fill="x", pady=(0, 18))
        label(bottom, textvariable=self.status, fg=ACCENT, bg=BG,
              justify="left", wraplength=900).pack(anchor="w")
        self.review.focus_set()

    def draw_meter(self):
        self.meter.delete("all")
        width = self.meter.winfo_width()
        if self.probability is not None:
            self.meter.create_rectangle(0, 0, width * self.probability, 14,
                                        fill="#269178", outline="")
        self.meter.create_line(width / 2, 0, width / 2, 14, fill="#7b939f", width=2)

    def reset_result(self):
        self.probability = None
        self.result.configure(text="Ожидает анализа", fg=MUTED)
        self.score.configure(text="—")
        self.description.configure(text="Нажмите «Определить тональность».")
        self.draw_meter()

    def changed(self, _event=None):
        if self.review.edit_modified():
            self.review.edit_modified(False)
            self.reset_result()
            self.status.set("Введите англоязычный отзыв о фильме.")

    def set_review(self, text):
        self.review.delete("1.0", "end")
        self.review.insert("1.0", text)
        self.review.edit_modified(False)
        self.reset_result()
        self.status.set("Пример готов. Нажмите «Определить тональность».")

    def clear(self):
        self.set_review("")

    def analyze(self):
        text = self.review.get("1.0", "end").strip()
        if not text:
            self.status.set("Введите отзыв перед анализом.")
            self.review.focus_set()
            return
        try:
            if self.model is None:
                self.model, self.vocab = sentiment.load_model()
            probability = sentiment.classify(self.model, self.vocab, text)
        except (OSError, ValueError, RuntimeError) as error:
            self.reset_result()
            self.status.set(str(error))
            return
        self.probability = probability
        positive = probability >= 0.5
        self.result.configure(text="Положительный отзыв" if positive else "Отрицательный отзыв",
                              fg="#136f53" if positive else "#b6453e")
        self.score.configure(text=f"{probability:.1%}")
        self.description.configure(text=f"Положительный класс: {probability:.1%}\n"
                                        f"Отрицательный класс: {1-probability:.1%}")
        self.draw_meter()
        self.status.set("Анализ завершён. Можно изменить текст и выполнить проверку повторно.")

    def train(self):
        if messagebox.askyesno("Обучение", "Обучить модель на IMDB заново (5 эпох)?",
                               parent=self.root):
            TrainingDialog(self.root, sentiment.ROOT / "sentiment.py",
                           sentiment.ROOT / "sentiment.pt", 5, self.reload_model)

    def reload_model(self):
        self.model = self.vocab = None
        self.reset_result()
        self.status.set("Новая модель сохранена. Можно анализировать отзывы.")


def launch():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = tk.Tk()
    SentimentApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch()
