"""Загрузка, смена активной модели и откат без удаления сохранённых версий."""
import json
import re

import joblib
import sklearn

from src.config import MODELS_DIR, MIN_PR_AUC, MIN_PRECISION, MIN_RECALL
from src.evaluate import load_model
from src.features import ALL_FEATURES


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_current(folder=MODELS_DIR):
    current = read_json(folder / "current.json")
    version = current["active_version"]
    if current["model_path"] != f"models/model_{version}.joblib":
        raise ValueError("Путь к модели не совпадает с версией.")
    return current


def load_version(version, folder=MODELS_DIR):
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError("Ожидается номер версии в формате v1, v2 и т. д.")
    if version == "v1" and folder == MODELS_DIR:
        model, info, _ = load_model()  # Сохраняем проверки исходной версии из практики 4.
        return model, info

    info = read_json(folder / f"model_{version}.json")
    if info["version"] != version or info["features"] != ALL_FEATURES:
        raise ValueError("Ошибка версии или состава признаков.")
    if info["sklearn_version"] != sklearn.__version__ or not 0 <= info["threshold"] <= 1:
        raise ValueError("Проверьте версию scikit-learn и порог модели.")
    model = joblib.load(folder / f"model_{version}.joblib")
    if list(model.feature_names_in_) != ALL_FEATURES:
        raise ValueError("Признаки модели отличаются от паспорта.")
    return model, info


def load_active_model(folder=MODELS_DIR):
    return load_version(read_current(folder)["active_version"], folder)


def can_replace(old, new):
    """Правило пункта 3.5. Сравнение без округления на одних и тех же сессиях."""
    return (new["pr_auc"] >= MIN_PR_AUC
            and new["precision"] >= MIN_PRECISION
            and new["recall"] >= MIN_RECALL
            and new["pr_auc"] > old["pr_auc"]
            and new["precision"] >= old["precision"])


def save_model(model, info, folder):
    name = "model_" + info["version"]
    if (folder / f"{name}.json").exists() or (folder / f"{name}.joblib").exists():
        raise ValueError(f"{name} уже существует.")
    with (folder / f"{name}.joblib").open("xb") as file:
        joblib.dump(model, file)
    with (folder / f"{name}.json").open("x", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2, allow_nan=False)


def _switch(version, previous, folder):
    load_version(version, folder)  # Сначала проверяем, что файл можно открыть.
    pointer = {"active_version": version, "model_path": f"models/model_{version}.joblib",
               "previous": previous}
    temp = folder / "current.json.tmp"
    temp.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    temp.replace(folder / "current.json")


def activate(version, folder=MODELS_DIR):
    current = read_current(folder)["active_version"]
    _, info = load_version(version, folder)
    if info.get("parent") != current:
        raise ValueError("Кандидат не сравнивался с текущей версией.")
    if not can_replace(info["active_metrics"], info["control_metrics"]):
        raise ValueError("Не выполнены условия замены из пункта 3.5.")
    _switch(version, current, folder)
    print(f"Активная версия изменена с {current} на {version}.")


def rollback(folder=MODELS_DIR):
    previous = read_current(folder).get("previous")
    if not previous:
        raise ValueError("Предыдущей версии нет. Откат не требуется.")
    _, info = load_version(previous, folder)
    _switch(previous, info.get("parent"), folder)
    print(f"Выполнен откат к {previous}.")
