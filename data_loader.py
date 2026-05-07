import torch
from torch.utils.data import Dataset
from encoder import ChessBoardEncoder
from collections import Counter

from theme_utils import normalize_theme_list


def build_theme_vocab(df, min_frequency=100):

    counter = Counter()

    for themes in df["themes"]:
        counter.update(normalize_theme_list(themes))

    vocab = {
        theme: idx
        for idx, (theme, count) in enumerate(counter.items())
        if count >= min_frequency
    }

    return vocab


class ChessPuzzleDataset(Dataset):

    def __init__(self, dataframe, theme_vocab):
        self.df = dataframe.reset_index(drop=True)
        self.encoder = ChessBoardEncoder()
        self.theme_vocab = theme_vocab
        self.num_themes = len(theme_vocab)

    def __len__(self):
        return len(self.df)

    def encode_themes(self, theme_array):
        """
        Convert 'fork pin mate' to a multi-hot vector.
        """
        vector = torch.zeros(self.num_themes)

        for theme in normalize_theme_list(theme_array):
            if theme in self.theme_vocab:
                idx = self.theme_vocab[theme]
                vector[idx] = 1.0

        return vector

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        fen = row["fen"]
        themes = row["themes"]
        rating = row["rating"]

        # FEN to board tensor
        board_tensor = self.encoder.encode(fen)
        board_tensor = torch.tensor(board_tensor)

        # Themes to multi-hot
        theme_vector = self.encode_themes(themes)

        # Normalize rating
        rating = torch.tensor(rating / 3000.0, dtype=torch.float32)

        return {
            "board": board_tensor,
            "themes": theme_vector,
            "rating": rating
        }
