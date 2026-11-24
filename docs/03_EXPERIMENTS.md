# Experiments Registry

Every training or evaluation run gets one row. Numbers are copied from the JSON named in the row (never typed from memory).
Run ID format: `P<phase>-<TASK>-<NNN>` (see CLAUDE.md §7). "val" = fold-0 validation unless the row says CV.
"test-clean" = clean-t1 unless stated. Use "—" when a column does not apply.

## Primary metric per task
| Task | Primary metric | Secondary |
|---|---|---|
| 4-class classification | macro-F1 | tumor sensitivity, balanced accuracy, ECE |
| Plane classification | accuracy | macro-F1 |
| Segmentation | mean Dice (tumor images) | mean IoU, no-tumor FP rate |
| Grad-CAM | pointing-game hit rate | energy inside mask |

## P0 — Environment
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| P0-ENV-001 | 2026-11-24 | — | .venv py3.11, torch 2.15.0+cu132, bf16 autocast | — | — | — | reports/metrics/env_check.json | Environment OK: GPU stack works, checks a–h all pass |

## P1 — Audit and shortcut probes
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P2 — Preprocessing checks
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P3 — Classification and plane classifier
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P4 — Segmentation
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P5 — Explainability
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P7 — Reproduction run
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## P8 — Extras (external test, ablations)
| ID | date | model | key config | val | test-official | test-clean | JSON | conclusion |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## Test-set evaluation log (leakage rule L5)
Every `--split test --final` run appends one row. A model appears here once per test set unless the Director approved a re-run.
| date-time | run ID | model run evaluated | test set (official / clean-t1 / clean-t2 / external) | reason | metrics JSON | approved by |
|---|---|---|---|---|---|---|
| | | | | | | |
