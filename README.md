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

## MetaHuman pipeline

Скан → MetaHuman с телом. Скан-данные (биометрия) в git не идут.

1. **Скан → GNM fit**: `uv run python -m lesman.fit data/input/scan.ply --up z` (или `lesman.fuse` для iPhone TrueDepth take).
2. **Подгонка обхвата**: `scripts/refit_circumference.py scan.ply fit.npz --circ 57.7 [--breadth --arc] -o out.obj` — лицо остаётся на скане, череп под реальные замеры рулеткой (волосы не раздувают голову).
3. **Чистая лысая голова** → `data/output/head_clean` (GNM-топология, без волос).
4. **MH-голова → цель**: `scripts/deform_mh_to_target.py mh_face.obj mh_gnm_fit.obj target_gnm.obj out.obj` — деформация MH-топологии через GNM-соответствие, низ шеи зафиксирован.
5. **UE**: `scripts/ue/ue_fresh_v6.py` в редакторе UE — новый MH-ассет, `set_body_mesh` + `fit_face_state` из деформированного меша. `scripts/ue/*_dump.py`, `probe_body.py` — дампы/проверки; `scripts/mh/*.ps1` — вызов UE editor MCP (127.0.0.1:8000) и захват скриншотов.

Пути в `scripts/ue`, `scripts/mh` захардкожены под `C:\PROJECTS\les.media\...`.
