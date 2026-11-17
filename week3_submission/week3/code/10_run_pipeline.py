"""STEP 10 - Central runner: executes the complete Week 3 pipeline with one command.

    python week3/code/10_run_pipeline.py --raw-dir /path/to/folder/with/the/six/csv/files

Order: 01 verify raw data -> 02..08 clean/transform/write -> 11 figures -> 09 validate.
Exit status: 0 = every check PASS/WARNING/NOT TESTED, 1 = at least one check FAILED, 2 = raw data not found.
Raw files are only read. Outputs: data_processed/ (data), week3/tables, week3/figures, week3/results, week3/logs, week3/docs.
"""
import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

import config
from common import ORDER, load_step, new_context, run_steps, setup_logging, write_json


def main(raw_dir: Path) -> int:
    log = setup_logging("10_run_pipeline")
    t0 = time.time()
    log.info("Week 3 pipeline started; raw data: %s; processed output: %s; seed %s", raw_dir, config.PROCESSED_DIR, config.SEED)
    try:
        # raw-file verification runs in its own process so that its memory is fully returned before the cleaning starts
        rc = subprocess.run([sys.executable, str(Path(__file__).with_name("01_data_inspection.py")), "--raw-dir", str(raw_dir)]).returncode
        if rc != 0:
            log.error("step 01 failed with exit code %s", rc)
            return rc
        ctx = new_context(raw_dir, log)
    except FileNotFoundError as e:
        log.error("%s", e)
        return 2
    try:
        run_steps(ctx, ORDER)
    except SystemExit as e:
        log.error("%s", e)
        return 1
    import numpy, pandas, pyarrow, scipy, sklearn, matplotlib, seaborn
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "pandas": pandas.__version__, "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
           "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "seaborn": seaborn.__version__, "pyarrow": pyarrow.__version__, "random_seed": config.SEED}
    summary = {"environment": env, "seconds_total": round(time.time() - t0, 1), "seconds_per_step": ctx["timing"], "rows_in": ctx["n_input"], "rows_out": ctx["n_output"],
               "validation_counts": ctx.get("validation_counts"), "operations_logged": len(ctx["ops"])}
    write_json(summary, config.RESULTS_DIR / "pipeline_summary.json")
    log.info("pipeline finished in %.0f s; validation: %s", time.time() - t0, ctx.get("validation_counts"))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the Sephora Week 3 cleaning pipeline")
    ap.add_argument("--raw-dir", default=str(config.RAW_DIR), help="folder with the five review CSVs and product_info.csv (default: <repo>/data or $SEPHORA_RAW_DIR)")
    args = ap.parse_args()
    sys.exit(main(Path(args.raw_dir)))
