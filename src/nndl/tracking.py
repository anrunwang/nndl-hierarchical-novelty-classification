"""Weights & Biases run setup: one entity/project for every run, with run metadata attached."""
import os

WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "nndl-novelty")


def start_run(name: str, group: str, config: dict, tags: list[str] | None = None, **kwargs):
    """Start a W&B run in the project's entity and project; config should include run_metadata()."""
    import wandb
    return wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, group=group,
                      config=config, tags=tags or [], reinit="finish_previous", **kwargs)


def epoch_logger(run, prefix: str = "ae/"):
    """Callback (epoch, stats) for autoencoder training that logs epoch means into an open run.

    Every key goes under `prefix` and is plotted against its own counter `<prefix>step`, so it never collides with
    the run's other steps (such as fine-tuning epochs); one call per epoch, no per-batch logging."""
    run.define_metric(f"{prefix}step")
    run.define_metric(f"{prefix}*", step_metric=f"{prefix}step")
    counter = {"n": 0}

    def log(epoch: int, stats: dict) -> None:
        run.log({**{f"{prefix}{k}": v for k, v in stats.items()}, f"{prefix}step": counter["n"]})
        counter["n"] += 1

    return log


def history_logger():
    """Callback that only records (epoch, stats); `replay(run, prefix)` logs the history into a run later."""
    history: list[tuple[int, dict]] = []

    def log(epoch: int, stats: dict) -> None:
        history.append((epoch, dict(stats)))

    def replay(run, prefix: str = "ae/") -> None:
        cb = epoch_logger(run, prefix)
        for epoch, stats in history:
            cb(epoch, stats)

    log.replay = replay
    log.history = history
    return log
