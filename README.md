**ФИО:** `Демьянчик Максим Юрьевич`

Датасет: [Online Retail (UCI)](https://archive.ics.uci.edu/dataset/352/online+retail).

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook experiments.ipynb
```