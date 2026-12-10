# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-03-30
# description: training code.
# Modified for MSFDA to load the experiment protocol, train each source expert
# independently, and record the selected checkpoint when training finishes.

import argparse
import logging
import os
import random
from datetime import timedelta

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import yaml
from torch.utils.data.distributed import DistributedSampler

from .checkpoints import begin_source_training, finish_source_training
from .dataset import SourceDataset
from .metrics import parse_metric_for_print
from .experiment import domain_suites, load_experiment, source_directory
from .model import MsfdaXceptionDetector
from .trainer import Trainer


class RankFilter(logging.Filter):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def filter(self, record):
        return not dist.is_initialized() or dist.get_rank() == self.rank


def create_logger(log_path, rank=0):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_path)
    file_handler.addFilter(RankFilter(rank))
    for handler in (file_handler, logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train a source-domain Xception detector.")
    parser.add_argument("--config", default="configs/within_category_xception.yaml")
    parser.add_argument("--train_dataset", nargs="+", required=True)
    parser.add_argument("--test_dataset", nargs="+")
    parser.add_argument(
        "--val_dataset",
        nargs="+",
        help="Select source checkpoints using the held-out validation split.",
    )
    parser.add_argument("--no-save_ckpt", dest="save_ckpt", action="store_false", default=True)
    parser.add_argument("--no-save_feat", dest="save_feat", action="store_false", default=True)
    parser.add_argument("--ddp", action="store_true", default=False)
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument(
        "--seed", type=int, default=None, help="Override manualSeed in detector YAML"
    )
    parser.add_argument(
        "--source-models", "--log-dir", default=None, help="Override source output directory"
    )
    return parser.parse_args()


def init_seed(config):
    if config["manualSeed"] is None:
        config["manualSeed"] = random.randint(1, 10000)
    random.seed(config["manualSeed"])
    np.random.seed(config["manualSeed"])
    torch.manual_seed(config["manualSeed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["manualSeed"])


def prepare_training_data(config):
    train_set = SourceDataset(config=config, mode="train")

    sampler = DistributedSampler(train_set) if config["ddp"] else None
    return torch.utils.data.DataLoader(
        train_set,
        batch_size=config["train_batchSize"],
        num_workers=int(config["workers"]),
        collate_fn=train_set.collate_fn,
        sampler=sampler,
        shuffle=sampler is None,
    )


def prepare_testing_data(config):
    loaders = {}
    mode = "val" if config.get("use_val_selection") else "test"
    for name in config["test_dataset"]:
        # Keep the checkpoint folder named after the domain when selecting on validation.
        settings = {**config, "test_dataset": name}
        if mode == "val":
            settings["val_dataset"] = name
        dataset = SourceDataset(config=settings, mode=mode)
        loaders[name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=config["test_batchSize"],
            num_workers=int(config["workers"]),
            collate_fn=dataset.collate_fn,
        )
    return loaders


def choose_optimizer(model, config):
    name = config["optimizer"]["type"]
    if name == "sgd":
        options = config["optimizer"][name]
        return optim.SGD(
            model.parameters(),
            lr=options["lr"],
            momentum=options["momentum"],
            weight_decay=options["weight_decay"],
        )
    if name == "adam":
        options = config["optimizer"][name]
        return optim.Adam(
            model.parameters(),
            lr=options["lr"],
            weight_decay=options["weight_decay"],
            betas=(options["beta1"], options["beta2"]),
            eps=options["eps"],
            amsgrad=options["amsgrad"],
        )
    raise NotImplementedError(f"Unsupported optimizer: {name}")


def choose_scheduler(config, optimizer):
    name = config.get("lr_scheduler")
    if name is None:
        return None
    if name == "step":
        return optim.lr_scheduler.StepLR(
            optimizer, step_size=config["lr_step"], gamma=config["lr_gamma"]
        )
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["lr_T_max"], eta_min=config["lr_eta_min"]
        )
    raise NotImplementedError(f"Unsupported scheduler: {name}")


def choose_metric(config):
    metric_scoring = config["metric_scoring"]
    if metric_scoring not in ["eer", "auc", "acc", "ap"]:
        raise NotImplementedError("metric {} is not implemented".format(metric_scoring))
    return metric_scoring


def main():
    args = parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
    protocol, settings = load_experiment(args.config)
    config = {**settings["detector"], **settings["train_source"]}
    suites = domain_suites(protocol)
    domains = args.train_dataset + (args.test_dataset or []) + (args.val_dataset or [])
    for name in domains:
        if not name.endswith("_ff") or name[:-3] not in suites:
            raise ValueError(f"Unknown source domain {name!r} for {args.config}")
    suite = suites[args.train_dataset[0][:-3]]
    config["source_models"] = args.source_models or str(source_directory(settings, suite))
    config["local_rank"] = args.local_rank
    if args.seed is not None:
        config["manualSeed"] = args.seed
    config["train_dataset"] = args.train_dataset
    config["test_dataset"] = args.test_dataset or args.train_dataset
    # Select source weights on held-out validation videos.
    config["use_val_selection"] = bool(args.val_dataset)
    if args.val_dataset:
        config["val_dataset"] = args.val_dataset
    config["save_ckpt"] = args.save_ckpt
    # create logger
    logger_path = config["source_models"]
    os.makedirs(logger_path, exist_ok=True)
    logger = create_logger(os.path.join(logger_path, "training.log"))
    logger.info("Save log to {}".format(logger_path))
    config["ddp"] = args.ddp
    # print configuration
    logger.info("--------------- Configuration ---------------")
    logger.info("Configuration\n%s", yaml.safe_dump(config, sort_keys=False))

    # init seed
    init_seed(config)

    # set cudnn benchmark if needed
    if config["cudnn"]:
        cudnn.benchmark = True
    if config["ddp"]:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        logger.addFilter(RankFilter(0))
    # prepare the training data loader
    train_data_loader = prepare_training_data(config)

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)

    # prepare the model (detector)
    model = MsfdaXceptionDetector(config)

    # prepare the optimizer
    optimizer = choose_optimizer(model, config)

    # prepare the scheduler
    scheduler = choose_scheduler(config, optimizer)

    # prepare the metric
    metric_scoring = choose_metric(config)

    # prepare the trainer
    trainer = Trainer(config, model, optimizer, scheduler, logger, metric_scoring)

    # Record source training completion for each saved checkpoint.
    source_paths = {}
    if config["save_ckpt"] and args.local_rank == 0:
        for domain in config["test_dataset"]:
            source_paths[domain] = os.path.join(
                config["source_models"], domain.removesuffix("_ff"), "ckpt_best.pth"
            )
            begin_source_training(source_paths[domain])
    completed_epochs = 0

    # start training
    for epoch in range(config["start_epoch"], config["nEpochs"] + 1):
        trainer.model.epoch = epoch
        best_metric = trainer.train_epoch(
            epoch=epoch,
            train_data_loader=train_data_loader,
            test_data_loaders=test_data_loaders,
        )
        completed_epochs += 1
        if best_metric is not None:
            logger.info(
                f"===> Epoch[{epoch}] end with testing {metric_scoring}: {parse_metric_for_print(best_metric)}!"
            )
    logger.info(
        "Stop Training on best Testing metric {}".format(parse_metric_for_print(best_metric))
    )
    # update
    if scheduler is not None:
        scheduler.step()

    for domain, checkpoint in source_paths.items():
        finish_source_training(
            checkpoint,
            method="msfda",
            completed_epochs=completed_epochs,
            expected_epochs=config["nEpochs"] - config["start_epoch"] + 1,
            best_epoch=trainer.source_best_epochs.get(domain),
            protocol=config,
        )

    # close the tensorboard writers
    for writer in trainer.writers.values():
        writer.close()


if __name__ == "__main__":
    main()
