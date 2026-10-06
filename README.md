# Les.Man

Подгонка параметрической головы GNM (Google, Apache 2.0) под сырые меши из Hunyuan3D / Tripo:
чистая квадовая топология, UV и мимика (шейп-ключи). Тело — своя база, шов по кольцу шеи GNM.

## Setup (Windows)
```powershell
git submodule update --init
uv sync
uv run python scripts/check_env.py
```
Модель GNM (~51 MB) скачивается при первом запуске в `~/.cache/gnm/models/`.

## Структура
- `third_party/GNM` — сабмодуль google/GNM
- `src/lesman` — пайплайн подгонки
- `scripts` — утилиты
- `data/input`, `data/output` — меши (в git не идут)
