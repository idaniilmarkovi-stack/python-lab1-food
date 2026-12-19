"""Окно Tkinter. Только собирает ввод и показывает ответ сервиса: расчёта и проверки данных здесь нет.

Запуск:  python -m src.desktop.app
Адрес сервиса берётся из переменной окружения API_URL (по умолчанию http://127.0.0.1:8000).

Запрос идёт в отдельном потоке, чтобы окно не замирало. Виджеты трогает только главный поток:
рабочий поток кладёт результат в очередь, а главный раз в 100 мс забирает его через after.
"""
import queue
import threading
import tkinter as tk
from datetime import date
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from src.desktop import render
from src.desktop.client import ApiClient, ApiError

POLL_MS = 100
DATA_SOURCES = ("LI", "GDSN", "NZGDSN")
ERROR_COLOR = "#b00020"


class App(tk.Tk):
    def __init__(self, client: ApiClient):
        super().__init__()
        self.client = client
        self.results: queue.Queue = queue.Queue()
        self.buttons: list[ttk.Button] = []
        self.title("Размер порции: сервис USDA Branded Foods")
        self.minsize(640, 640)
        self._build()
        self.after(POLL_MS, self.poll)

    # ------------------------------------------------------------ виджеты
    def _button(self, parent, text, command):
        button = ttk.Button(parent, text=text, command=command)
        self.buttons.append(button)
        return button

    def _build(self):
        pad = {"padx": 12, "pady": 4}
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        ttk.Label(top, text=f"Сервер: {self.client.base_url}").pack(side="left")
        self._button(top, "Проверить сервер", self.on_health).pack(side="right")

        group = ttk.LabelFrame(self, text="Категория продукта и важность признаков")
        group.pack(fill="x", **pad)
        self.group_var = tk.StringVar()
        ttk.Label(group, text="Имя категории:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(group, textvariable=self.group_var, width=44).grid(row=0, column=1, sticky="we", padx=6)
        self._button(group, "Статистика категории", self.on_stats).grid(row=0, column=2, padx=6)
        self.limit_var = tk.StringVar(value="10")
        ttk.Label(group, text="Сколько признаков:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Spinbox(group, from_=1, to=50, textvariable=self.limit_var, width=6).grid(
            row=1, column=1, sticky="w", padx=6)
        self._button(group, "Топ признаков", self.on_top).grid(row=1, column=2, padx=6)
        group.columnconfigure(1, weight=1)

        box = ttk.LabelFrame(self, text="Предсказание размера порции")
        box.pack(fill="x", **pad)
        self.category_var = tk.StringVar()
        self.weight_var = tk.StringVar()
        self.date_var = tk.StringVar(value=date.today().isoformat())
        self.source_var = tk.StringVar(value=DATA_SOURCES[0])
        ttk.Label(box, text="Категория:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(box, textvariable=self.category_var).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Label(box, text="Состав:").grid(row=1, column=0, sticky="nw", padx=6, pady=4)
        self.ingredients = tk.Text(box, height=4, width=48, wrap="word")
        self.ingredients.grid(row=1, column=1, sticky="we", padx=6)
        ttk.Label(box, text="Масса упаковки, г:").grid(row=2, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(box, textvariable=self.weight_var, width=14).grid(row=2, column=1, sticky="w", padx=6)
        ttk.Label(box, text="Дата изменения (ГГГГ-ММ-ДД):").grid(row=3, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(box, textvariable=self.date_var, width=14).grid(row=3, column=1, sticky="w", padx=6)
        ttk.Label(box, text="Источник данных:").grid(row=4, column=0, sticky="w", padx=6, pady=4)
        ttk.Combobox(box, textvariable=self.source_var, values=DATA_SOURCES, state="readonly",
                     width=12).grid(row=4, column=1, sticky="w", padx=6)
        self._button(box, "Предсказать", self.on_predict).grid(row=5, column=1, sticky="e", padx=6, pady=6)
        box.columnconfigure(1, weight=1)

        self.output = ScrolledText(self, height=10, wrap="word", state="disabled")
        self.output.pack(fill="both", expand=True, **pad)
        self.status = tk.Label(self, text="Готово", anchor="w", justify="left", wraplength=600)
        self.status.pack(fill="x", padx=12, pady=(0, 8))
        self.default_color = self.status.cget("fg")

    # ------------------------------------------------------------ обработчики кнопок
    def on_health(self):
        self.start(self.client.health, render.format_health)

    def on_stats(self):
        name = self.group_var.get().strip()
        if not name:
            self.show_error("Введите имя категории")
            return
        self.start(lambda: self.client.group_stats(name), render.format_stats)

    def on_top(self):
        limit = self.limit_var.get().strip()
        self.start(lambda: self.client.top_features(limit), render.format_top)

    def on_predict(self):
        weight = self.weight_var.get().strip().replace(",", ".")
        payload = {
            "category": self.category_var.get(),
            "ingredients": self.ingredients.get("1.0", "end"),
            "package_weight_g": weight or None,   # проверяет сервис: буквы вернут 422
            "modified_date": self.date_var.get().strip(),
            "data_source": self.source_var.get(),
        }
        self.start(lambda: self.client.predict(payload), render.format_prediction)

    # ------------------------------------------------------------ запрос в отдельном потоке
    def start(self, call, show):
        for button in self.buttons:
            button.config(state="disabled")
        self.status.config(text="Запрос отправлен", fg=self.default_color)
        threading.Thread(target=self.run, daemon=True, args=(call, show)).start()

    def run(self, call, show):
        """Работает в отдельном потоке: к виджетам не обращается."""
        try:
            self.results.put(("ok", call(), show))
        except ApiError as error:
            self.results.put(("error", str(error), None))
        except Exception as error:  # чтобы кнопки не остались выключенными при любом сбое
            self.results.put(("error", f"Непредвиденный сбой: {error}", None))

    def poll(self):
        while not self.results.empty():
            kind, payload, show = self.results.get()
            for button in self.buttons:
                button.config(state="normal")
            if kind == "ok":
                self.set_output(show(payload))
                self.status.config(text="Готово", fg=self.default_color)
            else:
                self.show_error(payload)
        self.after(POLL_MS, self.poll)

    # ------------------------------------------------------------ вывод
    def set_output(self, text: str):
        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.config(state="disabled")

    def show_error(self, message: str):
        self.set_output(message)
        self.status.config(text=message, fg=ERROR_COLOR)


def main() -> None:
    try:
        App(ApiClient()).mainloop()
    except tk.TclError as error:
        raise SystemExit(f"Не удалось открыть окно: {error}. На Linux установите пакет python3-tk, см. README.")


if __name__ == "__main__":
    main()
