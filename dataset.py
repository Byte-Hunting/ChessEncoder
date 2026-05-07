import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import random
from pathlib import Path

from theme_utils import normalize_theme_list



class PuzzleTripletDataset(Dataset):

    def __init__(
        self,
        tensor_path,
        data_path,
        max_negative_retries=512,
        tensor_dtype="auto",
        negative_batch_size=512,
        negative_strategy="hard",
        hard_negative_pool_size=2048,
        hard_negative_top_k=16,
        rating_weight=1.0,
        theme_count_weight=0.25,
        return_indices=False,
        return_pair_masks=False,
        cache_in_ram=False,
    ):

        df = self._read_metadata(data_path)
        self.N = len(df)
        self.max_negative_retries = max_negative_retries
        self.negative_batch_size = max(1, negative_batch_size)
        self.negative_strategy = negative_strategy
        self.hard_negative_pool_size = max(1, hard_negative_pool_size)
        self.hard_negative_top_k = max(1, hard_negative_top_k)
        self.rating_weight = max(0.0, rating_weight)
        self.theme_count_weight = max(0.0, theme_count_weight)
        self.return_indices = return_indices
        self.return_pair_masks = return_pair_masks
        self.cache_in_ram = cache_in_ram
        self.tensor_dtype = self._resolve_tensor_dtype(tensor_path, tensor_dtype)

        self._validate_tensor_file(tensor_path)

        tensors = np.memmap(
            tensor_path,
            dtype=self.tensor_dtype,
            mode= "r",
            shape= (self.N, 18,8,8)
        )
        if cache_in_ram:
            tensors = np.array(tensors, copy=True)
        self.tensors = tensors

        self.theme_to_id = {}
        self.theme_ids_list = []
        raw_themes = df["themes"].tolist()
        for themes in raw_themes:
            theme_ids = []
            for theme in normalize_theme_list(themes):
                theme_id = self.theme_to_id.setdefault(theme, len(self.theme_to_id))
                theme_ids.append(theme_id)
            self.theme_ids_list.append(tuple(dict.fromkeys(theme_ids)))

        self.theme_counts = np.asarray(
            [len(theme_ids) for theme_ids in self.theme_ids_list],
            dtype=np.float32,
        )
        self.ratings, self.has_ratings = self._prepare_ratings(df)

        # Build theme index without iterrows for large frames.
        self.theme_index = {}
        for idx, theme_ids in enumerate(self.theme_ids_list):
            for theme_id in theme_ids:
                self.theme_index.setdefault(theme_id, []).append(idx)

        self.theme_index = {
            theme_id: np.asarray(indices, dtype=np.int64)
            for theme_id, indices in self.theme_index.items()
        }
        self.theme_words = self._build_theme_words()

        self.positive_theme_ids = [
            tuple(
                theme_id for theme_id in theme_ids
                if len(self.theme_index[theme_id]) > 1
            )
            for theme_ids in self.theme_ids_list
        ]
        self.anchor_indices = np.asarray([
            idx
            for idx, theme_ids in enumerate(self.positive_theme_ids)
            if theme_ids
        ], dtype=np.int64)

        if len(self.anchor_indices) == 0:
            raise ValueError(
                "No anchors have a theme shared with another puzzle; cannot build triplets."
            )

    def _read_metadata(self, data_path):
        try:
            return pd.read_parquet(data_path, columns=["themes", "rating"])
        except Exception as exc:
            if isinstance(exc, (FileNotFoundError, ImportError)):
                raise
            return pd.read_parquet(data_path, columns=["themes"])

    def _prepare_ratings(self, df):
        if "rating" not in df:
            return np.zeros(self.N, dtype=np.float32), False

        ratings = pd.to_numeric(df["rating"], errors="coerce").to_numpy(dtype=np.float32)
        valid = np.isfinite(ratings)
        if not valid.any():
            return np.zeros(self.N, dtype=np.float32), False

        median_rating = np.median(ratings[valid])
        ratings[~valid] = median_rating
        return ratings, True

    def _build_theme_words(self):
        num_words = max(1, (len(self.theme_to_id) + 63) // 64)
        theme_words = np.zeros((self.N, num_words), dtype=np.uint64)

        for row_idx, theme_ids in enumerate(self.theme_ids_list):
            for theme_id in theme_ids:
                word_idx = theme_id // 64
                bit_idx = theme_id % 64
                theme_words[row_idx, word_idx] |= np.uint64(1) << np.uint64(bit_idx)

        return theme_words

    def _resolve_tensor_dtype(self, tensor_path, tensor_dtype):
        tensor_file = Path(tensor_path)
        if not tensor_file.exists():
            raise FileNotFoundError(
                f"Tensor file not found: {tensor_path}. "
                "Run `python3 precompute_tensors.py --parquet <parquet> --tensor <tensor>` first."
            )

        if tensor_dtype != "auto":
            return np.dtype(tensor_dtype)

        actual_bytes = tensor_file.stat().st_size
        for dtype in (np.dtype("float16"), np.dtype("float32")):
            expected_bytes = self.N * 18 * 8 * 8 * dtype.itemsize
            if actual_bytes == expected_bytes:
                return dtype

        raise ValueError(
            f"Cannot infer tensor dtype from {actual_bytes} bytes for {self.N} rows. "
            "Pass --tensor-dtype float16 or --tensor-dtype float32."
        )

    def _validate_tensor_file(self, tensor_path):
        tensor_file = Path(tensor_path)
        expected_bytes = self.N * 18 * 8 * 8 * self.tensor_dtype.itemsize
        actual_bytes = tensor_file.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Tensor file has size {actual_bytes} bytes, expected {expected_bytes} "
                f"bytes for {self.N} rows with dtype {self.tensor_dtype}. "
                "Re-run precompute_tensors.py with the same parquet and dtype."
            )



    def __len__(self):
        return len(self.anchor_indices)


    def sample_positive(self, anchor_idx):

        candidate_themes = self.positive_theme_ids[anchor_idx]
        if not candidate_themes:
            raise ValueError(f"Anchor {anchor_idx} has no possible positive sample.")

        theme = random.choice(candidate_themes)

        candidates = self.theme_index[theme]

        candidate_count = len(candidates)
        if candidate_count == 2:
            return candidates[1] if candidates[0] == anchor_idx else candidates[0]

        candidate_pos = random.randrange(candidate_count - 1)
        pos_idx = candidates[candidate_pos]
        if pos_idx == anchor_idx:
            pos_idx = candidates[-1]

        return int(pos_idx)
    

    def sample_negative(self, anchor_idx):
        if self.negative_strategy == "random":
            return self._sample_random_negative(anchor_idx)
        if self.negative_strategy == "hard":
            return self._sample_hard_negative(anchor_idx)
        raise ValueError(f"Unknown negative strategy: {self.negative_strategy}")

    def _valid_negative_mask(self, anchor_idx, candidates):
        anchor_words = self.theme_words[anchor_idx]
        overlaps = np.bitwise_and(self.theme_words[candidates], anchor_words)
        return (candidates != anchor_idx) & ~overlaps.any(axis=1)

    def _sample_random_negative(self, anchor_idx):
        n = self.N
        remaining = self.max_negative_retries
        while remaining > 0:
            size = min(self.negative_batch_size, remaining)
            candidates = np.random.randint(0, n, size=size, dtype=np.int64)
            valid = self._valid_negative_mask(anchor_idx, candidates)
            if valid.any():
                return int(candidates[np.flatnonzero(valid)[0]])
            remaining -= size

        start = random.randrange(n)
        for chunk_start in range(0, n, self.negative_batch_size):
            offsets = np.arange(
                chunk_start,
                min(chunk_start + self.negative_batch_size, n),
                dtype=np.int64,
            )
            candidates = (start + offsets) % n
            valid = self._valid_negative_mask(anchor_idx, candidates)
            if valid.any():
                return int(candidates[np.flatnonzero(valid)[0]])

        raise ValueError(f"Anchor {anchor_idx} has no disjoint negative sample.")

    def _sample_hard_negative(self, anchor_idx):
        candidates = self._collect_valid_negative_candidates(anchor_idx)
        if len(candidates) == 0:
            return self._sample_random_negative(anchor_idx)

        scores = self._score_negative_candidates(anchor_idx, candidates)
        top_k = min(self.hard_negative_top_k, len(candidates))
        top_positions = np.argpartition(scores, top_k - 1)[:top_k]
        return int(candidates[np.random.choice(top_positions)])

    def _collect_valid_negative_candidates(self, anchor_idx):
        n = self.N
        candidates_seen = 0
        valid_chunks = []
        target = self.hard_negative_pool_size
        max_candidates = max(target * 4, self.max_negative_retries)

        while candidates_seen < max_candidates:
            size = min(self.negative_batch_size, max_candidates - candidates_seen)
            candidates = np.random.randint(0, n, size=size, dtype=np.int64)
            valid = self._valid_negative_mask(anchor_idx, candidates)
            if valid.any():
                valid_chunks.append(candidates[valid])
                if sum(len(chunk) for chunk in valid_chunks) >= target:
                    break
            candidates_seen += size

        if not valid_chunks:
            return np.empty(0, dtype=np.int64)

        candidates = np.concatenate(valid_chunks)
        if len(candidates) > target:
            candidates = candidates[:target]
        return candidates

    def _score_negative_candidates(self, anchor_idx, candidates):
        rating_score = np.zeros(len(candidates), dtype=np.float32)
        if self.has_ratings and self.rating_weight > 0:
            rating_score = np.abs(self.ratings[candidates] - self.ratings[anchor_idx])
            rating_score = rating_score / 400.0

        theme_count_score = np.zeros(len(candidates), dtype=np.float32)
        if self.theme_count_weight > 0:
            theme_count_score = np.abs(
                self.theme_counts[candidates] - self.theme_counts[anchor_idx]
            )

        return (
            self.rating_weight * rating_score
            + self.theme_count_weight * theme_count_score
            + np.random.random(len(candidates)).astype(np.float32) * 1e-3
        )


    def __getitem__(self, idx):

        anchor_idx = self.anchor_indices[idx]
        pos_idx = self.sample_positive(anchor_idx)
        neg_idx = self.sample_negative(anchor_idx)

        if self.return_indices:
            return int(anchor_idx), int(pos_idx), int(neg_idx)

        return self._load_triplet(anchor_idx, pos_idx, neg_idx)

    def _load_triplet(self, anchor_idx, pos_idx, neg_idx):
        anchor_tensor = torch.from_numpy(self.tensors[anchor_idx].copy())
        pos_tensor = torch.from_numpy(self.tensors[pos_idx].copy())
        neg_tensor = torch.from_numpy(self.tensors[neg_idx].copy())
        return anchor_tensor, pos_tensor, neg_tensor

    def _build_pair_masks(self, anchor_indices, pos_indices, neg_indices):
        indices = np.concatenate([anchor_indices, pos_indices, neg_indices])
        theme_words = self.theme_words[indices]
        overlaps = np.bitwise_and(
            theme_words[:, None, :],
            theme_words[None, :, :],
        ).any(axis=2)
        same_puzzle = indices[:, None] == indices[None, :]

        positive_mask = overlaps & ~same_puzzle
        negative_mask = ~overlaps & ~same_puzzle

        return (
            torch.from_numpy(positive_mask),
            torch.from_numpy(negative_mask),
        )

    def collate_triplets(self, batch):
        if not self.return_indices:
            anchors, positives, negatives = zip(*batch)
            return (
                torch.stack(anchors),
                torch.stack(positives),
                torch.stack(negatives),
            )

        anchor_indices = np.fromiter((item[0] for item in batch), dtype=np.int64)
        pos_indices = np.fromiter((item[1] for item in batch), dtype=np.int64)
        neg_indices = np.fromiter((item[2] for item in batch), dtype=np.int64)

        anchor_tensor = torch.from_numpy(self.tensors[anchor_indices].copy())
        pos_tensor = torch.from_numpy(self.tensors[pos_indices].copy())
        neg_tensor = torch.from_numpy(self.tensors[neg_indices].copy())

        if self.return_pair_masks:
            positive_mask, negative_mask = self._build_pair_masks(
                anchor_indices,
                pos_indices,
                neg_indices,
            )
            return anchor_tensor, pos_tensor, neg_tensor, positive_mask, negative_mask

        return anchor_tensor, pos_tensor, neg_tensor
