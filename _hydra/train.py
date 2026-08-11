"""
train.py
========
Единая точка входа для TTE-моделей (DeepTTE, GridLSTM, MURAT, WDR, DeepIST, DeepIST-Vec, DeepI2T, DeepI2T-Vec).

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
from omegaconf import DictConfig, OmegaConf, open_dict
from hydra.core.hydra_config import HydraConfig

# GridLSTM хранит данные в папках с заглавной буквы (Beijing/Beijing_matched_trips.csv),
# остальные модели — в нижнем регистре. Резолвер позволяет держать один ключ city.
OmegaConf.register_new_resolver("capitalize", str.capitalize, replace=True)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    model_name = cfg.model.name

    # One switch for a real end-to-end smoke test across heterogeneous engines.
    # Epoch-based models run one epoch over a few batches; DeepIST-Vec converts
    # the same limits to a bounded number of iterations.
    if bool(cfg.get("smoke_test", False)):
        with open_dict(cfg):
            cfg.trainer.epochs = 1
            cfg.trainer.max_train_batches = int(cfg.smoke.train_batches)
            cfg.trainer.max_val_batches = int(cfg.smoke.val_batches)
            if "validation_step" in cfg.trainer:
                cfg.trainer.validation_step = min(
                    int(cfg.trainer.validation_step), int(cfg.smoke.train_batches)
                )
            if "print_step" in cfg.trainer:
                cfg.trainer.print_step = min(
                    int(cfg.trainer.print_step), int(cfg.smoke.train_batches)
                )
            cfg.trainer.save_checkpoints = False
        print(
            f"SMOKE TEST: train_batches={cfg.trainer.max_train_batches}, "
            f"val_batches={cfg.trainer.max_val_batches}, epochs=1"
        )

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
    elif model_name == "deepist":
        from src.deepist.engine import run
    elif model_name == "deepist_vec":
        from src.deepist_vec.engine import run
    elif model_name == "deepi2t":
        from src.deepi2t.engine import run
    elif model_name == "deepi2t_vec":
        from src.deepi2t_vec.engine import run
    elif model_name == "giftte":
        from src.giftte.engine import run
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    # run() возвращает best_val_mae — Hydra прокидывает это значение
    # Optuna-сэмплеру как objective при запуске с +hparams_search=...
    return run(cfg)


if __name__ == "__main__":
    main()
