"""
train.py
========
Единая точка входа для всех TTE-моделей (DeepTTE, GridLSTM, MURAT, WDR).

Модель выбирается группой `experiment` (conf/experiment/<model>.yaml): она
переключает model/dataset/trainer разом, потому что форматы данных у моделей
несовместимы и эти три группы всегда меняются вместе.

Город — общий top-level ключ `city`: пути к данным во всех группах dataset
собираются из него интерполяцией, так что менять его надо в одном месте.

Примеры запуска:
    python train.py experiment=deeptte
    python train.py experiment=deeptte city=harbin
    python train.py experiment=wdr model.bidirectional=true

    # несколько моделей на одном городе — за один запуск, в общий multirun/
    python train.py -m experiment=deeptte,gridlstm,murat,wdr city=harbin

    # перебор городов
    python train.py -m experiment=murat city=porto,harbin,beijing

Старые команды `--config-name <model>_config` продолжают работать: эти файлы
оставлены обёртками над config.yaml + experiment.
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig

# GridLSTM хранит данные в папках с заглавной буквы (Beijing/Beijing_matched_trips.csv),
# остальные модели — в нижнем регистре. Резолвер позволяет держать один ключ city.
OmegaConf.register_new_resolver("capitalize", str.capitalize, replace=True)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    model_name = cfg.model.name
    out_dir = HydraConfig.get().runtime.output_dir
    print(f"\n{'#' * 70}")
    print(f"#  МОДЕЛЬ: {model_name}   ГОРОД: {cfg.city}   SEED: {cfg.seed}")
    print(f"#  ВЫВОД : {out_dir}")
    print(f"{'#' * 70}\n")
    
    model_name = cfg.model.name

    if model_name == "deeptte":
        from src.deeptte.engine import run
    elif model_name == "gridlstm":
        from src.gridlstm.engine import run
    elif model_name == "murat":
        from src.murat.engine import run
    elif model_name == "wdr":
        from src.wdr.engine import run
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    # run() возвращает best_val_mae — Hydra прокидывает это значение
    # Optuna-сэмплеру как objective при запуске с +hparams_search=...
    return run(cfg)


if __name__ == "__main__":
    main()
