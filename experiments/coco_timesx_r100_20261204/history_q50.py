"""Chronos-2 point readout with exclusively the target history."""
import math

import numpy as np
import torch


def forecast_history(model, base, group):
    device = base.device
    horizon = 12
    history = torch.from_numpy(np.stack([record["history"][0] for record in group])).to(device, torch.float32)
    result = model(context=history, group_ids=torch.arange(len(group), device=device),
                   num_output_patches=math.ceil(horizon / base.chronos_config.output_patch_size))
    return result.quantile_preds[:, base.chronos_config.quantiles.index(.5), :horizon]
