"""Restart a paired-view training pass at the last completed optimizer boundary."""
import hashlib
import json
import random

import torch


def signature(args):
    cfg = {k: str(v) for k, v in vars(args).items() if k not in {"run", "workers", "resume_paired"}}
    with args.index.open("rb") as f:
        cfg["index_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return json.dumps(cfg, sort_keys=True)


def view_order(count, seed, already_seen):
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[already_seen:]


def save(path, model, optimizer, scheduler, config, step, seen, best):
    state = dict(params={k: p.detach() for k, p in model.named_parameters() if p.requires_grad},
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), config=config,
                 step=step, seen=seen, best=best, python_rng=random.getstate())
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    temp.replace(path)


def restore(path, model, optimizer, scheduler, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config:
        raise ValueError(f"paired-run settings or data changed since {path}")
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state["params"].keys():
        raise ValueError("checkpoint parameter names differ from the current model")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state["params"][name])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    return state["step"], state["seen"], state["best"]
