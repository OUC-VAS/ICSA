"""Train five experts in rotation using cached predictions for external supervision.

Each expert owns its student, EMA teacher, optimizer, center and RNG state.
Only the active student and teacher move to the training device.
"""

from __future__ import annotations

import copy
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from train_source.checkpoints import file_sha256

from .cycle_prior import (
    cycle_losses,
    external_targets,
    require_finite,
    score_prototypes,
    shared_scores,
)
from .data import parse_manifest_reference
from .reporting import (
    METRIC_FIELDS,
    TRAIN_FIELDS,
    append_rows,
    csv_count,
    evaluation_rows,
    gradient_diagnostics,
    prediction_diagnostics,
    prototype_rows,
    truncate_csv,
)
from .runtime import prune_completed_run, save_checkpoint, storage_status

CYCLE_DEFAULTS = dict(
    update_after_each_student=False,
    student_epochs=1,
    teacher_centering=True,
    self_distillation_views=dict(teacher="weak", student="strong"),
    rounds=3,
    weight_temperature=0.20,
    teacher_temperature=0.10,
    student_temperature=0.10,
    teacher_momentum=0.996,
    center_momentum=0.9,
    lambda_self=1.0,
    lambda_multi=0.10,
    backbone_lr=1e-5,
    neck_lr=1e-4,
    head_lr=1e-4,
    weight_decay=5e-5,
    grad_clip=1.0,
    freeze_head=True,
    freeze_bn=True,
    strict_external_consensus=False,
    log_interval=50,
    gradient_batches=3,
    checkpoint_retention="all",
)


def capture_rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sampler_seed(run_seed, round_index, student_id, epoch_index=1):
    # Rounds start at one and expert IDs at zero. Keep seeds stable across processes.
    return int(run_seed + 10000 * round_index + 100 * student_id + 1000000 * (epoch_index - 1))


def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                # Non-capturable AdamW keeps its step counter on the CPU.
                state[key] = value.cpu() if key == "step" else value.to(device)


def train_mode(model, freeze_bn):
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


@torch.no_grad()
def update_teacher(student, teacher, momentum):
    for source, target in zip(student.parameters(), teacher.parameters()):
        target.mul_(momentum).add_(source, alpha=1 - momentum)
    for source, target in zip(student.buffers(), teacher.buffers()):
        target.copy_(source)


@torch.no_grad()
def predict(model, loader, device):
    """Predict in manifest order with batch normalization frozen."""
    modes = [(module, module.training) for module in model.modules()]
    model.to(device).eval()
    probabilities, features, ids = [], [], []
    try:
        for batch in loader:
            output = model(batch["image"].to(device))
            require_finite("cache logits/features", output.logits, output.features)
            probabilities.append(output.logits.float().softmax(-1).cpu())
            features.append(F.normalize(output.features.float(), dim=-1).cpu())
            ids.append(batch["meta"]["sample_index"].cpu())
    finally:
        model.cpu()
        for module, training in modes:
            module.training = training
    return torch.cat(probabilities), torch.cat(features), torch.cat(ids)


class CycleTrainer:
    def __init__(
        self,
        students,
        fixed_loader,
        eval_loader,
        train_loader_factory,
        cfg,
        output_dir,
        device,
        metadata=None,
    ):
        if len(students) != 5:
            raise ValueError("MSFDA adaptation requires exactly five ordered source experts")
        self.cfg = cfg
        overrides = cfg.get("cycle", {})
        unknown = overrides.keys() - CYCLE_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unknown cycle settings: {', '.join(sorted(unknown))}")
        self.options = {**CYCLE_DEFAULTS, **overrides}
        if not np.isfinite(self.options["lambda_self"]) or self.options["lambda_self"] < 0:
            raise ValueError("cycle.lambda_self must be finite and nonnegative")
        if self.options["lambda_self"] == 0 and self.options["lambda_multi"] == 0:
            raise ValueError("At least one training loss coefficient must be nonzero")
        # Fill in omitted roles without mutating shared defaults.
        views = {
            **CYCLE_DEFAULTS["self_distillation_views"],
            **self.options["self_distillation_views"],
        }
        if set(views) != {"teacher", "student"} or any(
            v not in ("weak", "strong") for v in views.values()
        ):
            raise ValueError(
                "self_distillation_views requires teacher/student values of weak or strong"
            )
        self.options["self_distillation_views"] = views
        if type(self.options["teacher_centering"]) is not bool:
            raise ValueError("cycle.teacher_centering must be true or false")
        if type(self.options["update_after_each_student"]) is not bool:
            raise ValueError("cycle.update_after_each_student must be true or false")
        rounds = self.options["rounds"]
        if type(rounds) is not int or rounds < 1:
            raise ValueError("cycle.rounds must be a positive integer")
        epochs = self.options["student_epochs"]
        self.student_epochs = [epochs] * rounds if type(epochs) is int else epochs
        if (
            not isinstance(self.student_epochs, list)
            or len(self.student_epochs) != rounds
            or any(type(value) is not int or value < 1 for value in self.student_epochs)
        ):
            raise ValueError(
                "cycle.student_epochs must be a positive integer or one positive integer per round"
            )
        if self.options["checkpoint_retention"] not in ("all", "final_only"):
            raise ValueError("checkpoint_retention must be 'all' or 'final_only'")
        self.device = torch.device(device)
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fixed_loader, self.eval_loader = fixed_loader, eval_loader
        self.train_loader_factory = train_loader_factory
        self.seed = cfg["runtime"]["seed"]
        self.experts = []
        saved_rng = capture_rng()
        for e, student in enumerate(students):
            student.cpu().float()
            detector = student.detector
            detector.head.requires_grad_(not self.options["freeze_head"])
            teacher = copy.deepcopy(student).eval().requires_grad_(False)
            groups = [
                dict(params=detector.backbone.parameters(), lr=self.options["backbone_lr"]),
                dict(params=detector.neck.parameters(), lr=self.options["neck_lr"]),
            ]
            if not self.options["freeze_head"]:
                groups.append(dict(params=detector.head.parameters(), lr=self.options["head_lr"]))
            optimizer = torch.optim.AdamW(
                groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=self.options["weight_decay"]
            )
            seed_rng(self.seed + 100 * e)
            self.experts.append(
                dict(
                    student=student,
                    teacher=teacher,
                    optimizer=optimizer,
                    center=torch.zeros(2),
                    rng=capture_rng(),
                    steps=0,
                )
            )
        restore_rng(saved_rng)
        self.state = dict(round=1, completed=[], cache_state=0, phase="startup")
        self.cache = None
        self.run = metadata or {}
        self.run.update(
            config=cfg,
            cycle=self.options,
            seed=self.seed,
            run_id=self.root.name,
            precision="fp32",
            backward="combined",
        )
        self.cost = dict(
            train_seconds=0.0,
            cache_seconds=0.0,
            eval_seconds=0.0,
            save_seconds=0.0,
            wall_seconds=0.0,
            peak_gpu_bytes=0,
            optimizer_steps=0,
            training_samples=0,
            cache_expert_passes=0,
            eval_expert_passes=0,
        )
        self.started = time.perf_counter()
        self.wall_offset = 0.0
        self.logger = logging.getLogger(f"cycle.{self.root}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.file_handler = logging.FileHandler(self.root / "run.log", encoding="utf-8")
        self.logger.addHandler(self.file_handler)
        self.logger.addHandler(logging.StreamHandler())
        self.train_ids = torch.tensor(fixed_loader.dataset.df.sample_index.astype(int).tolist())
        self.id_to_row = {int(sample_id): row for row, sample_id in enumerate(self.train_ids)}
        if len(self.id_to_row) != len(self.train_ids):
            raise ValueError("sample_index must be unique in the fixed training list")
        train_df, eval_df = fixed_loader.dataset.df, eval_loader.dataset.df
        columns = ["sample_index", "image_path", "video_id", "frame_idx"]
        self.same_samples = (
            train_df[columns].reset_index(drop=True).equals(eval_df[columns].reset_index(drop=True))
        )
        self.same_samples = self.same_samples and (
            [fixed_loader.dataset._pick_path(row) for _, row in train_df.iterrows()]
            == [eval_loader.dataset._pick_path(row) for _, row in eval_df.iterrows()]
        )
        self.sample_records = {}
        for split, loader in [("train", fixed_loader), ("eval", eval_loader)]:
            self.sample_records[split] = [
                (
                    int(row.sample_index),
                    loader.dataset._pick_path(row),
                    str(row.video_id),
                    int(row.frame_idx),
                )
                for _, row in loader.dataset.df.iterrows()
            ]
        train_paths = {record[1] for record in self.sample_records["train"]}
        eval_paths = {record[1] for record in self.sample_records["eval"]}
        overlap = len(train_paths & eval_paths)
        self.run["train_eval_shared_frame_paths"] = overlap
        self.run["protocol"] = (
            "transductive_same_samples"
            if self.same_samples
            else "overlapping_sample_paths" if overlap else "disjoint_sample_paths"
        )

    def _log_file(self, message, *args):
        record = self.logger.makeRecord(
            self.logger.name, logging.INFO, "", 0, message, args, None
        )
        self.file_handler.emit(record)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _save(self, path, payload):
        start = time.perf_counter()
        save_checkpoint(path, payload)
        self.cost["save_seconds"] += time.perf_counter() - start

    def _write_run(self):
        self.cost["wall_seconds"] = self.wall_offset + time.perf_counter() - self.started
        if self.device.type == "cuda":
            self.cost["peak_gpu_bytes"] = max(
                self.cost["peak_gpu_bytes"], torch.cuda.max_memory_allocated(self.device)
            )
        self.run.update(
            stage=copy.deepcopy(self.state),
            costs=self.cost,
            storage=storage_status(self.root, self.options["rounds"]),
            wall_seconds_current_session=time.perf_counter() - self.started,
        )
        temporary = self.root / "run.yaml.tmp"
        temporary.write_text(
            yaml.safe_dump(self.run, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        temporary.replace(self.root / "run.yaml")

    def _boundary(self):
        """Commit the CPU resume state before updating the run summary."""
        states = []
        for expert in self.experts:
            state = {key: expert[key] for key in ("center", "rng", "steps")}
            for key in ("student", "teacher", "optimizer"):
                state[key] = expert[key].state_dict()
            states.append(state)
        self.cost["wall_seconds"] = self.wall_offset + time.perf_counter() - self.started
        self._save(
            self.root / "resume.pt",
            dict(
                experts=states,
                state=self.state,
                config=self.cfg,
                run=self.run,
                cost=self.cost,
                rng=capture_rng(),
                train_ids=self.train_ids,
                samples=self.sample_records,
                train_rows=csv_count(self.root / "train.csv"),
                metric_rows=csv_count(self.root / "metrics.csv"),
                next_sampler_seeds=[
                    sampler_seed(self.seed, self.state["round"], e) for e in range(5)
                ],
                # Store features in the rolling resume file for incremental refresh.
                pool_cache=(
                    {key: self.cache[key] for key in ("meta", "train")}
                    if self.options["update_after_each_student"]
                    and self.state["phase"] != "complete"
                    else None
                ),
            ),
        )
        self._write_run()

    def resume(self):
        if not (self.root / "resume.pt").is_file():
            raise FileNotFoundError(
                "No resume.pt: final_only removes training state after completion; "
                "student weights alone cannot resume training. Use python -m adapt.evaluate for evaluation "
                "or a new output directory for another run."
            )
        saved = torch.load(self.root / "resume.pt", map_location="cpu", weights_only=False)
        previous_config = saved["config"]
        if previous_config != self.cfg or saved["samples"] != self.sample_records:
            raise ValueError("Resume requires the original config and sampled training list")
        original = saved["run"]
        if original["cycle"] != self.options:
            raise ValueError("Resume requires the same effective cycle settings")
        for key in ("experts", "train_manifest", "eval_manifest", "view"):
            previous, current = original.get(key), self.run.get(key)
            if previous == current:
                continue
            if key == "experts" and previous and current:
                # Relocated source weights must still match the original experts in order.
                records = original.get("source_records", [])
                if len(previous) == len(current) == len(records) and all(
                    old == new
                    or (record.get("existing_source_record") or {}).get("checkpoint_sha256")
                    == file_sha256(new)
                    for old, new, record in zip(previous, current, records)
                ):
                    continue
            if key in {"train_manifest", "eval_manifest"} and previous and current:
                previous = parse_manifest_reference(previous)
                current = parse_manifest_reference(current)
            if previous != current:
                raise ValueError(f"Resume metadata changed: {key}")
        for expert, state in zip(self.experts, saved["experts"]):
            for key in ("student", "teacher", "optimizer"):
                expert[key].load_state_dict(state[key])
            for key in ("center", "rng", "steps"):
                expert[key] = state[key]
        self.state, self.cost, self.run = saved["state"], saved["cost"], original
        self.wall_offset = self.cost["wall_seconds"]
        self.cache = torch.load(
            self.root / "cache" / f"r{self.state['cache_state']:02d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if saved.get("pool_cache") is not None:
            self.cache.update(saved["pool_cache"])
        if self.cache["meta"]["model_state"] != self.state["cache_state"]:
            raise ValueError("Resume supervision cache belongs to a different round")
        restore_rng(saved["rng"])
        truncate_csv(self.root / "train.csv", saved["train_rows"], fields=TRAIN_FIELDS)
        truncate_csv(self.root / "metrics.csv", saved["metric_rows"])
        self.logger.info("Resumed %s; unfinished student/refresh will be replayed", self.state)

    def _log_evaluation(self, state_index, rows):
        # Display domain names while preserving the expert indices in metrics.csv.
        manifest = self.run.get("eval_manifest", "target")
        target_name = Path(manifest.split("#", 1)[0]).stem.removesuffix("_ff")
        source_paths = self.run.get("experts", [])
        metrics = {}
        for row in rows:
            key = (row["object"], row["level"], row["metric"])
            metrics[key] = row["value"]

        self.logger.info(
            (
                "[eval r%02d] Initial pool"
                if state_index == 0
                else "[eval r%02d] All five students updated"
            ),
            state_index,
        )
        for name in ("soft", "uniform"):
            self.logger.info(
                "[eval r%02d] target=%s %-7s frame_auc=%.4f video_auc=%.4f frame_bacc=%.4f video_bacc=%.4f",
                state_index,
                target_name,
                name,
                metrics[(name, "frame", "auc")],
                metrics[(name, "video", "auc")],
                metrics[(name, "frame", "bacc")],
                metrics[(name, "video", "bacc")],
            )
        for e in range(len(self.experts)):
            name = f"expert_{e}"
            source_name = (
                Path(source_paths[e]).parent.name.removesuffix("_ff")
                if e < len(source_paths)
                else name
            )
            self.logger.info(
                "[eval r%02d] source=%s frame_auc=%.4f video_auc=%.4f",
                state_index,
                source_name,
                metrics[(name, "frame", "auc")],
                metrics[(name, "video", "auc")],
            )

    def _score_train(self, p, z, supervision_round=None):
        centers, valid, stats = score_prototypes(z, p)
        for e, detail in enumerate(stats):
            if not valid[e]:
                self.logger.info(
                    "Neutral score alignment: expert=%s reason=%s", e, detail["reason"]
                )
        temperature = self.options["weight_temperature"]
        # Score the whole pool before excluding each student from its external teachers.
        train = shared_scores(p, z, centers, valid, temperature)
        train["sample_index"] = self.train_ids
        if self.options["update_after_each_student"]:
            train["features"] = z
        if supervision_round is not None and supervision_round <= self.options["rounds"]:
            train["supervision_round"] = supervision_round
            if self.options["lambda_multi"] != 0:
                train["q_external"] = external_targets(
                    train, temperature, self.options["strict_external_consensus"]
                )
        return train, centers, valid, stats

    def refresh_student(self, round_index, e):
        """Replace one expert's predictions and update supervision for the remaining students."""
        start = time.perf_counter()
        self.logger.info("Refreshing pool after round=%d student=%d", round_index, e)
        prob, feat, ids = predict(self.experts[e]["student"], self.fixed_loader, self.device)
        if not torch.equal(ids, self.train_ids):
            raise ValueError("Fixed loader changed sample order")
        self._synchronize()
        inference_seconds = time.perf_counter() - start
        p, z = self.cache["train"]["p"].clone(), self.cache["train"]["features"].clone()
        p[:, e], z[:, e] = prob, feat
        self.cost["cache_expert_passes"] += 1
        # The end-of-round refresh prepares supervision after the final student.
        train, _, _, _ = self._score_train(p, z, round_index if e < 4 else None)
        self.cache = {
            **self.cache,
            "train": train,
            "meta": {
                **self.cache["meta"],
                "updating_round": round_index,
                "updated_students": [*self.state["completed"], e],
                "pool_inference_seconds": inference_seconds
                + (self.cache["meta"].get("pool_inference_seconds", 0.0) if e else 0.0),
            },
        }
        self._synchronize()
        self.cost["cache_seconds"] += time.perf_counter() - start

    def refresh(self, state_index):
        self.logger.info("Refreshing complete expert pool r%02d", state_index)
        start = time.perf_counter()
        reuse = (
            self.options["update_after_each_student"]
            and self.cache is not None
            and self.cache["meta"].get("updating_round") == state_index
            and self.cache["meta"].get("updated_students") == list(range(5))
        )
        if reuse:
            p, z = self.cache["train"]["p"], self.cache["train"]["features"]
        else:
            probabilities, features = [], []
            for expert in self.experts:
                prob, feat, ids = predict(expert["student"], self.fixed_loader, self.device)
                if not torch.equal(ids, self.train_ids):
                    raise ValueError("Fixed loader changed sample order")
                probabilities.append(prob)
                features.append(feat)
            p, z = torch.stack(probabilities, 1), torch.stack(features, 1)
            self.cost["cache_expert_passes"] += 5
        self._synchronize()
        cache_inference_seconds = (
            self.cache["meta"]["pool_inference_seconds"] if reuse else time.perf_counter() - start
        )
        train, centers, valid, stats = self._score_train(p, z, state_index + 1)
        temperature = self.options["weight_temperature"]
        self._synchronize()
        self.cost["cache_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        if self.same_samples:
            evaluation = {
                key: value
                for key, value in train.items()
                if key in {"p", "C", "A", "R", "w", "q_all", "sample_index"}
            }
        else:
            eval_p, eval_z = [], []
            for expert in self.experts:
                prob, feat, eval_ids = predict(expert["student"], self.eval_loader, self.device)
                eval_p.append(prob)
                eval_z.append(feat)
            evaluation = shared_scores(
                torch.stack(eval_p, 1), torch.stack(eval_z, 1), centers, valid, temperature
            )
            evaluation["sample_index"] = eval_ids
            self.cost["eval_expert_passes"] += 5
        self._synchronize()
        inference_seconds = time.perf_counter() - start
        if self.same_samples:
            inference_seconds = cache_inference_seconds
        rows = prediction_diagnostics(state_index, "train", train)
        rows += prediction_diagnostics(state_index, "eval", evaluation)
        performance_rows = evaluation_rows(state_index, evaluation, self.eval_loader.dataset.df)
        rows += performance_rows
        self._log_evaluation(state_index, performance_rows)
        previous = self.cache["prototypes"] if self.cache else None
        rows += prototype_rows(state_index, centers, valid, stats, previous)
        append_rows(self.root / "metrics.csv", METRIC_FIELDS, rows)
        self.cost["eval_seconds"] += time.perf_counter() - start
        self.run["inference"] = dict(
            batch_size=self.eval_loader.batch_size,
            seconds=inference_seconds,
            frames=len(self.eval_loader.dataset),
            experts=5,
            reused_train_predictions=self.same_samples,
            frames_per_second=len(self.eval_loader.dataset) / inference_seconds,
            timing_scope="five sequential experts including data loading and CPU transfers",
        )
        self.cache = dict(
            meta=dict(
                version="msfda_cycle",
                run_id=self.root.name,
                model_state=state_index,
                self_distillation_views=self.options["self_distillation_views"],
                teacher_centering=self.options["teacher_centering"],
                expert_order=self.run.get("experts", list(range(5))),
                classes=["real", "fake"],
                train_manifest=self.run.get("train_manifest"),
                eval_manifest=self.run.get("eval_manifest"),
                view=self.run.get("view"),
                eval_reuses_train=self.same_samples,
            ),
            prototypes=dict(score=centers, score_valid=valid, score_stats=stats),
            train=train,
            eval=evaluation,
        )
        # Full features are needed only for incremental refresh and exact resume.
        disk_cache = {
            **self.cache,
            "train": {key: value for key, value in train.items() if key != "features"},
        }
        self._save(self.root / "cache" / f"r{state_index:02d}.pt", disk_cache)
        self.state["cache_state"] = state_index

    def train_student(self, round_index, e):
        for epoch_index in range(1, self.student_epochs[round_index - 1] + 1):
            self._train_student_epoch(round_index, e, epoch_index)

    def _train_student_epoch(self, round_index, e, epoch_index):
        expert, options = self.experts[e], self.options
        student, teacher, optimizer = (expert[key] for key in ("student", "teacher", "optimizer"))
        self_enabled = options["lambda_self"] != 0
        student.to(self.device)
        if self_enabled:
            teacher.to(self.device).eval()
        optimizer_to(optimizer, self.device)
        center = expert["center"].to(self.device)
        restore_rng(expert["rng"])
        seed = sampler_seed(self.seed, round_index, e, epoch_index)
        loader = self.train_loader_factory(seed)
        train_mode(student, options["freeze_bn"])
        parameters = [
            p for group in optimizer.param_groups for p in group["params"] if p.requires_grad
        ]
        diagnostic_parameters = [
            p
            for module in (student.detector.backbone, student.detector.neck)
            for p in module.parameters()
            if p.requires_grad
        ]
        supervision = self.cache["train"]
        multi_enabled = options["lambda_multi"] != 0
        epoch_totals, window_totals = {}, {}
        epoch_n = window_n = window_batches = 0
        optimizer_steps = 0
        start = window_start = time.perf_counter()
        self._log_file(
            "Train round=%d student=%d epoch=%d/%d seed=%d self_weight=%s multi_weight=%s",
            round_index,
            e,
            epoch_index,
            self.student_epochs[round_index - 1],
            seed,
            options["lambda_self"],
            options["lambda_multi"],
        )
        self._log_file(
            "Self distillation views=%s teacher_centering=%s",
            options["self_distillation_views"],
            options["teacher_centering"],
        )

        def summary(totals, n, batches, row_type, seconds, step):
            row = dict(
                round=round_index,
                student_id=e,
                epoch=epoch_index,
                step=step,
                row_type=row_type,
                sampler_seed=seed,
                n=n,
                batches=batches,
                seconds=seconds,
            )
            for key, value in totals.items():
                row[key] = value / n
            append_rows(self.root / "train.csv", TRAIN_FIELDS, [row])
            self._log_file(
                "[train %s] round=%d student=%d epoch=%d step=%d loss=%.5f "
                "self_w=%.5f multi_w=%.5f",
                row_type,
                round_index,
                e,
                epoch_index,
                step,
                row["total"],
                row["self_weighted"],
                row["multi_weighted"],
            )

        desc = (
            f"Round {round_index}/{options['rounds']} | "
            f"Student {e} | "
            f"Epoch {epoch_index}/{self.student_epochs[round_index - 1]}"
        )
        with tqdm(loader, total=len(loader), desc=desc, dynamic_ncols=True, leave=True) as progress:
            for batch_index, batch in enumerate(progress):
                ids = batch["meta"]["sample_index"].tolist()
                rows = torch.tensor([self.id_to_row[int(sample_id)] for sample_id in ids])
                external = (
                    supervision["q_external"][rows, e].to(self.device) if multi_enabled else None
                )
                views = options["self_distillation_views"]
                view_keys = {"weak": "image_w", "strong": "image_s"}
                # Reuse the sampled tensor when both roles select the same view.
                optimizer.zero_grad(set_to_none=True)
                ordinary = self_target = None
                if self_enabled:
                    with torch.no_grad():
                        teacher_image = batch[view_keys[views["teacher"]]].to(self.device)
                        teacher_output = teacher(teacher_image)
                        require_finite(
                            "teacher logits/features",
                            teacher_output.logits,
                            teacher_output.features,
                        )
                        ordinary = teacher_output.logits.softmax(-1)
                        self_logits = teacher_output.logits
                        if options["teacher_centering"]:
                            # Form the target with the previous center before updating it.
                            self_logits = self_logits - center
                            center.mul_(options["center_momentum"]).add_(
                                teacher_output.logits.mean(0),
                                alpha=1 - options["center_momentum"],
                            )
                        self_target = (self_logits / options["teacher_temperature"]).softmax(-1)
                self_output = None
                if self_enabled:
                    student_image = batch[view_keys[views["student"]]].to(self.device)
                    self_output = student(student_image)
                    require_finite(
                        "student logits/features", self_output.logits, self_output.features
                    )
                fixed = None
                if multi_enabled:
                    fixed = student(batch["image_0"].to(self.device))
                    require_finite("student fixed logits/features", fixed.logits, fixed.features)
                raw = cycle_losses(
                    self_output,
                    fixed,
                    self_target,
                    external,
                    options["student_temperature"],
                    multi_enabled=multi_enabled,
                    self_enabled=self_enabled,
                )
                weighted = dict(
                    self=options["lambda_self"] * raw["self"],
                    multi=options["lambda_multi"] * raw["multi"],
                )
                total = sum(weighted.values())
                require_finite("loss", *raw.values(), total)
                if batch_index < options["gradient_batches"]:
                    diagnostic = gradient_diagnostics(weighted, diagnostic_parameters)
                    diagnostic.update(
                        round=round_index,
                        student_id=e,
                        epoch=epoch_index,
                        step=expert["steps"] + 1,
                        row_type="gradient",
                        sampler_seed=seed,
                        n=len(ids),
                    )
                    append_rows(self.root / "train.csv", TRAIN_FIELDS, [diagnostic])
                total.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters, options["grad_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                expert["steps"] += 1
                optimizer_steps += 1
                if self_enabled:
                    update_teacher(student, teacher, options["teacher_momentum"])
                n = len(ids)
                values = {
                    **{f"{key}_raw": float(value.detach()) for key, value in raw.items()},
                    **{f"{key}_weighted": float(value.detach()) for key, value in weighted.items()},
                    "total": float(total.detach()),
                    "grad_norm": float(grad_norm),
                    "clip_ratio": min(1.0, options["grad_clip"] / (float(grad_norm) + 1e-6)),
                    # NaN marks a diagnostic whose loss branch was disabled.
                    "ema_fake_probability": (
                        float(ordinary[:, 1].mean()) if ordinary is not None else float("nan")
                    ),
                    "ema_fake_argmax": (
                        float(ordinary.argmax(-1).float().mean())
                        if ordinary is not None
                        else float("nan")
                    ),
                    # This column also holds uncentered targets when centering is disabled.
                    "centered_fake_probability": (
                        float(self_target[:, 1].mean()) if self_target is not None else float("nan")
                    ),
                    "centered_fake_argmax": (
                        float(self_target.argmax(-1).float().mean())
                        if self_target is not None
                        else float("nan")
                    ),
                    "center_norm": float(center.norm()),
                }
                for totals in (epoch_totals, window_totals):
                    for key, value in values.items():
                        totals[key] = totals.get(key, 0.0) + value * n
                epoch_n += n
                window_n += n
                window_batches += 1
                progress.set_postfix(
                    loss=f"{epoch_totals['total'] / epoch_n:.5f}",
                    self_w=f"{epoch_totals['self_weighted'] / epoch_n:.5f}",
                    multi_w=f"{epoch_totals['multi_weighted'] / epoch_n:.5f}",
                    refresh=False,
                )
                if (batch_index + 1) % options["log_interval"] == 0:
                    self._synchronize()
                    summary(
                        window_totals,
                        window_n,
                        window_batches,
                        "window",
                        time.perf_counter() - window_start,
                        expert["steps"],
                    )
                    window_totals, window_n, window_batches = {}, 0, 0
                    window_start = time.perf_counter()
            if epoch_n:
                progress.set_postfix(
                    loss=f"{epoch_totals['total'] / epoch_n:.5f}",
                    self_w=f"{epoch_totals['self_weighted'] / epoch_n:.5f}",
                    multi_w=f"{epoch_totals['multi_weighted'] / epoch_n:.5f}",
                    refresh=True,
                )
        self._synchronize()
        elapsed = time.perf_counter() - start
        if window_n:
            summary(
                window_totals,
                window_n,
                window_batches,
                "window",
                time.perf_counter() - window_start,
                expert["steps"],
            )
        summary(epoch_totals, epoch_n, len(loader), "epoch", elapsed, expert["steps"])
        expert.update(center=center.cpu(), rng=capture_rng())
        student.cpu()
        teacher.cpu()
        optimizer_to(optimizer, "cpu")
        self.cost["train_seconds"] += elapsed
        self.cost["optimizer_steps"] += optimizer_steps
        self.cost["training_samples"] += epoch_n

    def fit(self, resume=False):
        # Validate the request before overwriting existing run metadata.
        run_accepted = False
        try:
            if resume:
                self.resume()
                run_accepted = True
            else:
                record_path = self.root / "run.yaml"
                existing = yaml.safe_load(record_path.read_text()) if record_path.exists() else None
                if (self.root / "resume.pt").exists() or (
                    existing is not None and existing["stage"]["phase"] != "startup"
                ):
                    raise FileExistsError(
                        "Run already exists; pass --resume if training state is retained, "
                        "otherwise use a new output directory"
                    )
                run_accepted = True
                import pandas as pd

                sample_frames = []
                for split, loader in [("train", self.fixed_loader), ("eval", self.eval_loader)]:
                    frame = loader.dataset.df[
                        ["sample_index", "image_path", "video_id", "frame_idx"]
                    ].copy()
                    frame.insert(0, "split", split)
                    frame["resolved_image_path"] = [
                        loader.dataset._pick_path(row) for _, row in loader.dataset.df.iterrows()
                    ]
                    sample_frames.append(frame)
                pd.concat(sample_frames).to_csv(self.root / "samples.csv", index=False)
                # Discard uncommitted logs before retrying a failed initial cache.
                truncate_csv(self.root / "train.csv", 0)
                truncate_csv(self.root / "metrics.csv", 0)
                self.refresh(0)
                self.state["phase"] = "training"
                self._boundary()
            while self.state["phase"] != "complete":
                round_index = self.state["round"]
                for e in range(5):
                    if e in self.state["completed"]:
                        continue
                    self.train_student(round_index, e)
                    if self.options["update_after_each_student"]:
                        self.refresh_student(round_index, e)
                    self.state["completed"].append(e)
                    if len(self.state["completed"]) == 5:
                        self.state["phase"] = "refresh"
                    self._boundary()
                if (
                    self.options["checkpoint_retention"] == "all"
                    or round_index == self.options["rounds"]
                ):
                    self._save(
                        self.root / "checkpoints" / f"r{round_index:02d}.pt",
                        dict(
                            students=[e["student"].state_dict() for e in self.experts],
                            expert_order=self.run.get("experts", list(range(5))),
                            round=round_index,
                            config="../run.yaml",
                        ),
                    )
                self.refresh(round_index)
                if round_index == self.options["rounds"]:
                    self.state["phase"] = "complete"
                else:
                    self.state.update(round=round_index + 1, completed=[], phase="training")
                self._boundary()
            if self.options["checkpoint_retention"] == "final_only":
                # Release resume state only after committing the final weights and predictions.
                try:
                    removed, size = prune_completed_run(self.root)
                    self.logger.info(
                        "Storage final_only: removed %s (%.3f GiB); final weights and all caches kept",
                        removed,
                        size / 2**30,
                    )
                except OSError:
                    self.logger.warning(
                        "Training complete, but storage cleanup was interrupted; "
                        "the completed run is available for evaluation",
                        exc_info=True,
                    )
            self.logger.info("Complete: final student ensemble r%02d", self.options["rounds"])
        except Exception:
            self.logger.exception(
                "Training unit failed; resume.pt remains the last complete boundary"
            )
            raise
        finally:
            if run_accepted:
                self._write_run()
            for handler in list(self.logger.handlers):
                handler.close()
                self.logger.removeHandler(handler)
