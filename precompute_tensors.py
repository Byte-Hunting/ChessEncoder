import pandas as pd
import numpy as np
from tqdm import tqdm
from encoder import ChessBoardEncoder
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute board tensors from puzzle parquet.")
    parser.add_argument(
        "--parquet",
        default="./data/lichess_clean.parquet",
        help="Input puzzle metadata parquet.",
    )
    parser.add_argument(
        "--tensor",
        default="./data/tensors.dat",
        help="Output memmap tensor file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output tensor file if it already exists.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "float32"),
        default="float16",
        help="Output tensor dtype. float16 uses half the disk and is usually enough for training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tensor_path = Path(args.tensor)

    if tensor_path.exists() and not args.force:
        raise FileExistsError(
            f"{tensor_path} already exists. Pass --force to overwrite it."
        )

    tensor_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.parquet, columns=["fen"])
    encoder = ChessBoardEncoder()
    n = len(df)

    tensor_memmap = np.memmap(
        tensor_path,
        dtype=args.dtype,
        mode="w+",
        shape=(n, 18, 8, 8)
    )

    for i, fen in enumerate(tqdm(df["fen"], total=n)):
        tensor_memmap[i] = encoder.encode(fen)

    tensor_memmap.flush()
    print(f"Done encoding {n} boards to {tensor_path} as {args.dtype}!")


if __name__ == "__main__":
    main()
