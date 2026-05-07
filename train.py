import argparse
import os
import time
import torch
from torch.utils.data import DataLoader

from dataset import PuzzleTripletDataset
from cnn_encoder import chessCNNEncoder
from loss import BatchHardTripletLoss, TripletLoss


def default_num_workers() -> int:
    # Kaggle notebooks often misbehave with many workers + fork; keep it small.
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return 2
    return min(8, (os.cpu_count() or 4))


def parse_args():
    p = argparse.ArgumentParser(description="Train chess triplet encoder")
    p.add_argument(
        "--tensor",
        default=os.environ.get("CHESSNET_TENSOR", "./data/tensors.dat"),
        help="Memmap tensor file (run precompute_tensors.py if missing)",
    )
    p.add_argument(
        "--parquet",
        default=os.environ.get("CHESSNET_PARQUET", "./data/lichess_clean.parquet"),
        help="Puzzle metadata parquet",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument(
        "--loss",
        choices=("batch-hard", "triplet"),
        default="batch-hard",
        help="batch-hard uses all theme positives/negatives inside each batch",
    )
    p.add_argument("--embedding-dim", type=int, default=256)
    p.add_argument("--model-width", type=int, default=96)
    p.add_argument("--res-blocks", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--num-workers",
        type=int,
        default=-1,
        help="DataLoader workers; -1 = auto (2 on Kaggle, else up to 8)",
    )
    p.add_argument(
        "--checkpoint",
        default="",
        help="If set, save state_dict here (e.g. /kaggle/working/chess_encoder.pt)",
    )
    p.add_argument(
        "--tensor-dtype",
        choices=("auto", "float16", "float32"),
        default="auto",
        help="Memmap tensor dtype; auto infers from file size",
    )
    p.add_argument(
        "--max-negative-retries",
        type=int,
        default=512,
        help="Random negative candidates to try before a vectorized full scan",
    )
    p.add_argument(
        "--negative-batch-size",
        type=int,
        default=512,
        help="Vectorized negative candidates checked per sampling pass",
    )
    p.add_argument(
        "--negative-strategy",
        choices=("hard", "random"),
        default="hard",
        help="hard mines disjoint negatives with similar rating/theme count",
    )
    p.add_argument(
        "--hard-negative-pool-size",
        type=int,
        default=2048,
        help="Valid disjoint negative candidates to score per anchor",
    )
    p.add_argument(
        "--hard-negative-top-k",
        type=int,
        default=16,
        help="Randomly choose from the top-k hardest scored negatives",
    )
    p.add_argument(
        "--rating-weight",
        type=float,
        default=1.0,
        help="Hard-negative score weight for rating closeness",
    )
    p.add_argument(
        "--theme-count-weight",
        type=float,
        default=0.25,
        help="Hard-negative score weight for similar number of themes",
    )
    p.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="DataLoader prefetch factor when workers > 0",
    )
    p.add_argument(
        "--keep-last",
        action="store_true",
        help="Keep final partial batch; default drops it for fixed-size GPU batches",
    )
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Stop each epoch after this many batches; 0 means full epoch",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile for the model when available",
    )
    p.add_argument(
        "--cache-in-ram",
        action="store_true",
        help="Load tensor cache into RAM instead of random-reading the memmap",
    )
    return p.parse_args()


def forward_triplet_embeddings(model, anchor, positive, negative):
    """One CNN forward for anchor|positive|negative."""
    x = torch.cat([anchor, positive, negative], dim=0)
    return model(x)


def forward_triplet(model, anchor, positive, negative):
    emb = forward_triplet_embeddings(model, anchor, positive, negative)
    b = anchor.shape[0]
    return emb.split(b, dim=0)


def configure_torch(device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def main():
    args = parse_args()
    nw = args.num_workers if args.num_workers >= 0 else default_num_workers()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    configure_torch(device)

    dataset = PuzzleTripletDataset(
        args.tensor,
        args.parquet,
        tensor_dtype=args.tensor_dtype,
        max_negative_retries=args.max_negative_retries,
        negative_batch_size=args.negative_batch_size,
        negative_strategy=args.negative_strategy,
        hard_negative_pool_size=args.hard_negative_pool_size,
        hard_negative_top_k=args.hard_negative_top_k,
        rating_weight=args.rating_weight,
        theme_count_weight=args.theme_count_weight,
        return_indices=True,
        return_pair_masks=args.loss == "batch-hard",
        cache_in_ram=args.cache_in_ram,
    )
    dl_kw = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        drop_last=not args.keep_last,
        collate_fn=dataset.collate_triplets,
    )
    if nw > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(dataset, **dl_kw)

    model = chessCNNEncoder(
        embedding_dim=args.embedding_dim,
        channels=args.model_width,
        num_blocks=args.res_blocks,
        dropout=args.dropout,
    ).to(device)
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch version.")
        model = torch.compile(model)
    model.train()

    if args.loss == "batch-hard":
        criterion = BatchHardTripletLoss(margin=args.margin)
    else:
        criterion = TripletLoss(margin=args.margin)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"device={device} tensor={args.tensor} parquet={args.parquet} "
        f"workers={nw} rows={len(dataset)} dtype={dataset.tensor_dtype} "
        f"themes={len(dataset.theme_to_id)} cache={'ram' if args.cache_in_ram else 'memmap'} "
        f"negatives={args.negative_strategy}/pool{args.hard_negative_pool_size}/top{args.hard_negative_top_k} "
        f"loss={args.loss} margin={args.margin} "
        f"model=width{args.model_width}/blocks{args.res_blocks}/emb{args.embedding_dim}"
    )
    print("Training starts...")
    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for epoch in range(args.epochs):
        total_loss = 0.0
        steps = 0
        seen_samples = 0
        epoch_start = time.perf_counter()
        for idx, batch in enumerate(loader):
            if args.max_steps and idx >= args.max_steps:
                break

            anchor, positive, negative = batch[:3]
            seen_samples += anchor.shape[0]
            anchor = anchor.to(device, dtype=torch.float32, non_blocking=True)
            positive = positive.to(device, dtype=torch.float32, non_blocking=True)
            negative = negative.to(device, dtype=torch.float32, non_blocking=True)

            with torch.amp.autocast(autocast_device, enabled=use_amp):
                if args.loss == "batch-hard":
                    positive_mask, negative_mask = batch[3:]
                    positive_mask = positive_mask.to(device, non_blocking=True)
                    negative_mask = negative_mask.to(device, non_blocking=True)
                    embeddings = forward_triplet_embeddings(
                        model,
                        anchor,
                        positive,
                        negative,
                    )
                    loss = criterion(embeddings, positive_mask, negative_mask)
                else:
                    emb_a, emb_p, emb_n = forward_triplet(
                        model,
                        anchor,
                        positive,
                        negative,
                    )
                    loss = criterion(emb_a, emb_p, emb_n)

            if args.log_every > 0 and idx % args.log_every == 0:
                print(f"Step {idx}, Loss: {loss.item():.4f}")

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            steps += 1

        elapsed = time.perf_counter() - epoch_start
        if steps == 0:
            print(f"Epoch {epoch}: no batches processed")
            continue
        print(
            f"Epoch {epoch}: Loss = {total_loss / steps:.4f}, "
            f"samples/s = {seen_samples / elapsed:.1f}"
        )

    if args.checkpoint:
        model_to_save = model._orig_mod if hasattr(model, "_orig_mod") else model
        torch.save(model_to_save.state_dict(), args.checkpoint)
        print(f"Saved weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
