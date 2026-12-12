"""Score eight policy candidates as members of two fixed five-rollout groups."""
from hashlib import sha256

import numpy as np
import torch
from coco_ts.parsing import parse_forecast


def decode_anchors(tokenizer, items, history, horizon):
    if len(items) != 8:
        raise ValueError("Expected two groups of four anchors")
    forecasts, methods = [], []
    for index, item in enumerate(items):
        text = tokenizer.decode(item["tokens"], skip_special_tokens=True)
        values, status = parse_forecast(text, horizon, index, history)
        if len(values) != horizon or not np.isfinite(values).all():
            values = [history[-1]] * horizon
            status = {"method": "nonfinite_fallback"}
        forecasts.append(values)
        methods.append(status["method"])
    return np.asarray(forecasts, dtype=np.float64).reshape(2, 4, horizon), methods


class GroupJudge:
    def __init__(self, judge, anchors):
        self.judge = judge
        self.anchors = anchors
        self.anchor_errors = None

    @torch.inference_mode()
    def score(self, row, target, trajectories):
        judge = self.judge
        eps = 1e-8
        x, center, std, _ = judge.normalize_history(row["history"])
        scale = std or 1.
        truth = (target - center) / (scale + eps)
        horizon = len(truth)
        candidates = np.asarray(trajectories, dtype=np.float64)
        if candidates.shape != (8, horizon) or self.anchors.shape != (2, 4, horizon):
            raise ValueError("Expected eight candidates and two teams of four anchors")
        sid = row["id"]
        if sid not in judge.history_errors:
            forecasts, _ = judge.pipeline.predict_quantiles([x], prediction_length=horizon,
                                                             quantile_levels=[.5], predict_batches_jointly=False)
            judge.history_errors[sid] = float(np.abs(forecasts[0].float().cpu().numpy().reshape(horizon) - truth).mean())
        seed = int(sha256(sid.encode()).hexdigest()[:7], 16)
        inputs = []
        for partners in self.anchors:
            for candidate in candidates:
                group = np.vstack((partners, candidate))
                median = ((np.median(group, axis=0) - center) / (scale + eps)).astype(np.float32)
                variance = np.var(group, axis=0).astype(np.float32)
                past, future = judge.covariate_frames(x[None], median[None], variance[None], [scale], seed=seed)
                inputs.append(dict(target=x,
                                   past_covariates={k: past[k].to_numpy() for k in ("llm_cov", "confidence")},
                                   future_covariates={k: future[k].to_numpy() for k in ("llm_cov", "confidence")}))
        forecasts, _ = judge.pipeline.predict_quantiles(inputs, prediction_length=horizon,
                                                        quantile_levels=[.5], predict_batches_jointly=False)
        errors = np.asarray([np.abs(p.float().cpu().numpy().reshape(horizon) - truth).mean()
                             for p in forecasts], dtype=np.float64).reshape(2, 8)
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite common-anchor scores")
        self.anchor_errors = errors.tolist()
        return judge.history_errors[sid], errors.mean(axis=0).tolist()
