# strategic-goal-setting

## Python-пакет

Конфигурация и зависимости находятся в [pyproject.toml](./pyproject.toml),
исходники пакета — непосредственно в [strategic-goal-setting/](./strategic-goal-setting/).
Setuptools сопоставляет этот каталог имени импорта `strategic_goal_setting`.

Установка из корня репозитория в окружении ноутбука:

```shell
python -m pip install -e .
```

Пример импорта: [package_import.ipynb](./notebooks/package_import.ipynb).
Существующие исследовательские модули пока остаются на прежних местах.

## Эксперименты с показателями

Файл `requirements.txt` оставлен как ссылка на editable-установку проекта.
Скопируйте `.env.example` в `.env` и задайте `ROUTERAI_API_KEY`. Файл `.env`
игнорируется Git; пример не содержит секрета. Переменные окружения имеют приоритет.

Общий вызов находится в [f_hat.py](./f_hat.py):

```python
from f_hat import FHatEvaluator, estimate_f

judge = FHatEvaluator(catalog, model="openai/gpt-6-luna")
result = estimate_f(goal_name, task_name, binary_vector, judge=judge)
print(result.score, result.precision, result.recall)
```

Модель оценивает полноту R и полезный кредит каждого выбранного показателя.
P — средний кредит. Код вычисляет IoU-подобный балл `P*R/(P+R-P*R)`.
Идеальное множество не известно: это семантический прокси Jaccard, не точный IoU
с эталоном. Пустой набор оценивается нулём без API-вызова.

- [test.ipynb](./notebooks/test.ipynb) — контрольные наборы и генетический поиск.
  После изменения критерия старые выводы очищены; новые результаты ГА пишутся
  отдельно, в `data/ga_iou_experiment.json`.
- [stability.ipynb](./notebooks/stability.ipynb) — повторные оценки luna/luna-pro,
  чувствительность к шуму, межмодельное и экспертное согласие. Результаты
  сохраняются постепенно; повторный запуск продолжает незавершённые задания.
  Для независимого нового прогона поменяйте `RUN_NAME`.

Реальные эксперты заполняют `data/stability_iou/expert_ratings.json`, созданный
ноутбуком. Пока форма пуста, экспертное согласие не вычисляется. После заполнения
в текущем ядре достаточно выполнить последнюю ячейку анализа. После перезапуска
ядра можно выполнить ноутбук целиком: успешные запросы того же прогона читаются
из файла и не повторяются.

Проверки общего оценщика: `python -m unittest discover -s tests -v`.
