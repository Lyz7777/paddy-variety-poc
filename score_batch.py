"""Batch scoring from the command line.

    python score_batch.py input.csv output.csv

The input needs the columns hectares, agriblock, soil_type, nursery. Rows outside the
training domain are written to <output>_rejected.csv with the reason, instead of failing.
"""
import sys
from pathlib import Path

import pandas as pd

from paddy_utils import drift_report, load_model, predict, validate


def main(src: str, dst: str) -> None:
    model, card = load_model()
    df = pd.read_csv(src)
    X, rejected = validate(df)
    scored = df.loc[X.index].join(predict(model, X))
    scored.to_csv(dst, index=False)
    if len(rejected):
        rej_path = Path(dst).with_name(Path(dst).stem + "_rejected.csv")
        rejected.to_csv(rej_path, index=False)
        print(f"{len(rejected)} rows rejected -> {rej_path}")
    print(f"{len(scored)} rows scored -> {dst} (model {card['model']['version']})")
    if len(X) >= 30:
        print(drift_report(X, card).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
