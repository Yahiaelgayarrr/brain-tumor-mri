"""P3.7: add the leakage-by-partner-location section to ``p3_eval_official.json`` and regenerate the headline table.

``python -m btmri.eval.leakage_partner``

Post-processing only: no model is loaded, no image is opened, nothing is fitted. The official summary is rebuilt from the saved
predictions and every section it already had must come out unchanged, so this cannot silently alter a reported number.
"""

from __future__ import annotations

import json

from btmri.eval import comparison_report as cr
from btmri.eval import final_report as F
from btmri.utils.metrics_io import write_metrics_json
from btmri.utils.paths import METRICS

RUN_ID = "P3-REP-022"
NEW_KEY = "leakage_by_partner_location"


def main() -> None:
    paths = F.Paths()
    path = METRICS / "p3_eval_official.json"
    old = json.loads(path.read_text())["metrics"]
    new = F.eval_summary(paths, "official", F.leakage_reference())
    rebuilt = json.loads(json.dumps(new), parse_constant=lambda _: None)  # the writer stores NaN ("undefined") as null
    changed = [
        k
        for k in old
        if k != NEW_KEY and json.dumps(old[k], sort_keys=True) != json.dumps(rebuilt.get(k), sort_keys=True)
    ]
    if changed:
        raise SystemExit(f"sections of {path.name} would change: {changed}")
    write_metrics_json(
        path,
        run_id=RUN_ID,
        phase=3,
        task="REP",
        cfg=cr.comparison_config(
            {"report": "leakage_by_partner_location", "run_id_model": F.CLS_RUN, "set": "official"}
        ),
        metrics=new,
        artifacts=[F.rel(path), new["source_json"], new["predictions"]],
        split=new["set_label"],
    )
    (METRICS / F.TABLE_NAME).write_text(F.headline_table(paths) + "\n", encoding="utf-8")
    print("->", F.rel(path))
    print("->", F.rel(METRICS / F.TABLE_NAME))


if __name__ == "__main__":
    main()
