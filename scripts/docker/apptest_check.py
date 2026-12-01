"""Run the Streamlit app script headless with Streamlit's AppTest and check it (P8a.5, Brief K5). Runs INSIDE the image.

It is sent to the container on stdin (``docker exec -i NAME python - < scripts/docker/apptest_check.py``), so nothing is
copied into the read-only image. Checks: the script runs without an exception, and the text of the "About this build"
expander is exactly what ``btmri about`` prints. Prints one JSON object; exit status 0 = both hold.

The sample picker is hidden in the image (no data/raw), so this exercises the page, the About panels and the model-free
parts; the models themselves are exercised by ``python -m btmri.contract.check``.
"""

import json
import subprocess
import sys

from streamlit.testing.v1 import AppTest

APP = "/app/app/streamlit_app.py"


def main() -> int:
    at = AppTest.from_file(APP, default_timeout=180).run()
    exceptions = [str(e.value)[:300] for e in at.exception]
    build = next((e for e in at.expander if e.label == "About this build"), None)
    shown = build.code[0].value if build is not None and build.code else None
    cli = subprocess.run(["btmri", "about"], capture_output=True, text=True, check=False).stdout.rstrip("\n")
    result = {
        "exceptions": exceptions,
        "expanders": [e.label for e in at.expander],
        "about_build_present": shown is not None,
        "about_build_equals_cli": shown is not None and shown.rstrip("\n") == cli,
        "samples_hidden_info": any("Sample images are not available" in str(i.value) for i in at.sidebar.info),
    }
    print(json.dumps(result))
    return 0 if not exceptions and result["about_build_equals_cli"] else 1


sys.exit(main())
