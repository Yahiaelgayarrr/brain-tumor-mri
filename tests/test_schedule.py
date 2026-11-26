"""The real schedule of a 30-epoch run (98 steps per epoch, fold 0), driven through the same LambdaLR the trainer builds."""
import pytest
import torch

from btmri.train.engine import lr_factor

EPOCHS, STEPS, WARMUP_EPOCHS, LR = 30, 98, 1, 2e-4


def _lrs() -> list[float]:
    """lr used at every optimizer step."""
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, STEPS * WARMUP_EPOCHS, STEPS * EPOCHS))
    out = []
    for _ in range(STEPS * EPOCHS):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return out


def test_lr_schedule_of_the_full_run():
    lrs = _lrs()
    end_of_warmup = STEPS * WARMUP_EPOCHS - 1                       # last step of epoch 1 (0-based)
    assert len(lrs) == 2940
    assert lrs[0] == pytest.approx(LR / STEPS) and lrs[0] < 0.02 * LR      # ≈ 0 at step 0
    assert all(a < b for a, b in zip(lrs[:end_of_warmup], lrs[1:end_of_warmup + 1]))
    assert lrs[end_of_warmup] == pytest.approx(LR) and max(lrs) == pytest.approx(LR)
    after = lrs[end_of_warmup:]
    assert all(a >= b for a, b in zip(after, after[1:]))            # monotone non-increasing after warm-up
    assert 0.0 <= lrs[-1] < 1e-3 * LR                               # ≈ 0 at the last step
