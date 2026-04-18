import pandas as pd
import numpy as np
from tqdm import tqdm
from encoder import ChessBoardEncoder

df = pd.read_parquet("./data/lichess_clean.parquet")

encoder = ChessBoardEncoder()

N = len(df)

TENSOR_PATH = "./data/tensors.dat"

# create memmap file
tensor_memmap = np.memmap(
    TENSOR_PATH,
    dtype="float32",
    mode="w+",
    shape=(N, 18, 8, 8)
)

for i in tqdm(range(N)):

    fen = df.iloc[i]["fen"]

    tensor = encoder.encode(fen)

    tensor_memmap[i] = tensor

# flush to disk
tensor_memmap.flush()

print("Done encoding!")