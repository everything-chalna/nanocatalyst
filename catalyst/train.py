"""Training loop for Catalyst Transformer — pure JAX/Flax on TPU."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state

from catalyst.config import CatalystConfig
from catalyst.loader import load_parquet, make_batches, shard_batch
from catalyst.model import CatalystTransformer, compute_loss


class TrainState(train_state.TrainState):
    """Extended train state (placeholder for future additions)."""
    pass


# ---------------------------------------------------------------------------
# LR Schedule: Warmup-Stable-Decay (WSD)
# ---------------------------------------------------------------------------

def wsd_schedule(
    total_steps: int,
    lr_max: float,
    warmup_frac: float = 0.02,
    decay_frac: float = 0.3,
) -> optax.Schedule:
    """Warmup → Stable → Cosine Decay schedule.

    Args:
        total_steps: total training steps
        lr_max: peak learning rate
        warmup_frac: fraction of steps for warmup
        decay_frac: fraction of remaining steps for decay
    """
    warmup_steps = max(int(total_steps * warmup_frac), 1)
    remaining = total_steps - warmup_steps
    stable_steps = max(int(remaining * (1 - decay_frac)), 1)
    decay_steps = max(total_steps - warmup_steps - stable_steps, 1)

    return optax.join_schedules(
        schedules=[
            optax.linear_schedule(0.0, lr_max, warmup_steps),
            optax.constant_schedule(lr_max),
            optax.cosine_decay_schedule(lr_max, decay_steps),
        ],
        boundaries=[warmup_steps, warmup_steps + stable_steps],
    )


# ---------------------------------------------------------------------------
# Train / Eval steps
# ---------------------------------------------------------------------------

def create_train_state(
    config: CatalystConfig,
    rng: jax.Array,
    total_steps: int,
) -> TrainState:
    """Initialize model + optimizer."""
    model = CatalystTransformer(config)
    dummy = jnp.ones((1, 32), dtype=jnp.int32)
    params = model.init(rng, dummy)

    schedule = wsd_schedule(
        total_steps=total_steps,
        lr_max=config.learning_rate,
        warmup_frac=config.warmup_frac,
    )

    tx = optax.chain(
        optax.clip_by_global_norm(config.grad_clip),
        optax.adamw(
            learning_rate=schedule,
            weight_decay=config.weight_decay,
        ),
    )

    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def train_step(state, batch, config):
    """Single training step (for pmap).

    Args:
        state: TrainState (replicated)
        batch: dict with 'input_ids' and 'loss_mask' (sharded per device)
        config: CatalystConfig

    Returns:
        (loss, new_state)
    """
    model = CatalystTransformer(config)

    def loss_fn(params):
        return compute_loss(params, batch, config, model)

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    # Average gradients across devices
    grads = jax.lax.pmean(grads, axis_name="devices")
    loss = jax.lax.pmean(loss, axis_name="devices")
    new_state = state.apply_gradients(grads=grads)
    return loss, new_state


def eval_step(state, batch, config):
    """Single eval step (for pmap).

    Returns:
        (loss_sum, token_count) for proper averaging
    """
    model = CatalystTransformer(config)
    logits = model.apply(state.params, batch["input_ids"][:, :-1], train=False)
    targets = batch["input_ids"][:, 1:]
    mask = batch["loss_mask"][:, 1:]

    log_probs = jax.nn.log_softmax(logits, axis=-1)
    target_log_probs = jnp.take_along_axis(
        log_probs, targets[:, :, None], axis=-1
    ).squeeze(-1)

    loss_sum = -jnp.sum(target_log_probs * mask)
    token_count = jnp.sum(mask)

    loss_sum = jax.lax.psum(loss_sum, axis_name="devices")
    token_count = jax.lax.psum(token_count, axis_name="devices")
    return loss_sum, token_count


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(state, config: CatalystConfig, run_dir: Path, epoch: int):
    """Save checkpoint using orbax."""
    import shutil

    import orbax.checkpoint as ocp

    run_dir = run_dir.resolve()
    ckpt_dir = run_dir / f"ckpt_{epoch}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save params (unreplicate first if needed)
    params = jax.tree.map(lambda x: x[0], state.params)

    # Remove existing params dir if present (orbax refuses to overwrite)
    params_dir = ckpt_dir / "params"
    if params_dir.exists():
        shutil.rmtree(params_dir)

    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(str(params_dir), params)

    # Save config alongside
    config.save(run_dir / "config.json")


def load_checkpoint(run_dir: Path, epoch: int, config: CatalystConfig):
    """Load checkpoint params."""
    import orbax.checkpoint as ocp

    ckpt_dir = run_dir / f"ckpt_{epoch}"

    # Create abstract target for restore
    model = CatalystTransformer(config)
    dummy = jnp.ones((1, 32), dtype=jnp.int32)
    abstract_params = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)

    checkpointer = ocp.PyTreeCheckpointer()
    params = checkpointer.restore(str(ckpt_dir / "params"), item=abstract_params)
    return params


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_metrics(log_file: Path, step: int, **kwargs):
    """Append a JSON line to metrics log."""
    entry = {"step": step, "timestamp": time.time(), **kwargs}
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Evaluate full dataset
# ---------------------------------------------------------------------------

def evaluate(state, data, config, p_eval_step, n_devices):
    """Evaluate on full dataset, return average loss."""
    total_loss = 0.0
    total_tokens = 0
    batch_size = config.per_device_batch * n_devices
    rng = np.random.default_rng(0)

    for batch in make_batches(data, batch_size, rng, shuffle=False):
        sharded = shard_batch(batch, n_devices)
        loss_sum, token_count = p_eval_step(state, sharded)
        total_loss += float(loss_sum[0])
        total_tokens += float(token_count[0])

    return total_loss / max(total_tokens, 1)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(
    depth: int,
    data_path: str,
    tokenizer_path: str,
    epochs: int = 20,
    run_name: str | None = None,
    output_dir: str = "runs",
    mlp_type: str = "relu2",
    logit_cap: float = 15.0,
    use_residual_scalars: bool = True,
):
    """Full training run."""
    from tokenizers import Tokenizer as HFTokenizer

    # Auto-detect vocab_size from tokenizer (+1 for pad token)
    tok_file = tokenizer_path
    if Path(tok_file).is_dir():
        tok_file = str(Path(tok_file) / "tokenizer.json")
    tok = HFTokenizer.from_file(tok_file)
    vocab = tok.get_vocab()
    vocab_size = max(vocab.values()) + 2  # +1 for max_id→size, +1 for pad token

    config = CatalystConfig(
        depth=depth, vocab_size=vocab_size, num_epochs=epochs,
        mlp_type=mlp_type, logit_cap=logit_cap,
        use_residual_scalars=use_residual_scalars,
    )
    n_devices = jax.device_count()
    batch_size = config.per_device_batch * n_devices

    print("=== Catalyst Trainer ===")
    print(f"  depth={depth}, params≈{config.approx_params:,}")
    print(f"  vocab_size={config.vocab_size} (from {tokenizer_path})")
    print(f"  n_embd={config.n_embd}, n_head={config.n_head}, n_layer={config.n_layer}")
    print(f"  mlp={config.mlp_type}, logit_cap={config.logit_cap}, residual_scalars={config.use_residual_scalars}")
    print(f"  devices={n_devices}, per_device_batch={config.per_device_batch}")
    print(f"  total_batch={batch_size}")
    print()

    # Load data
    print("Loading training data...")
    train_data = load_parquet(f"{data_path}/train.parquet")
    print(f"  train: {train_data['input_ids'].shape[0]} samples")
    assert train_data["input_ids"].max() < config.vocab_size, \
        f"Token ID {train_data['input_ids'].max()} >= vocab_size {config.vocab_size}"

    print("Loading validation data...")
    val_data = load_parquet(f"{data_path}/val.parquet")
    print(f"  val: {val_data['input_ids'].shape[0]} samples")

    # Compute total steps
    n_train = train_data["input_ids"].shape[0]
    steps_per_epoch = n_train // batch_size
    total_steps = steps_per_epoch * epochs
    print(f"  steps_per_epoch={steps_per_epoch}, total_steps={total_steps}")

    # Setup
    run_name = run_name or f"depth{depth}"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "metrics.jsonl"

    config.save(run_dir / "config.json")

    # Init model
    rng = jax.random.PRNGKey(42)
    state = create_train_state(config, rng, total_steps)

    # Replicate state across devices
    state = jax.device_put_replicated(state, jax.devices())

    # pmap train/eval steps
    p_train_step = jax.pmap(
        lambda s, b: train_step(s, b, config),
        axis_name="devices",
    )
    p_eval_step = jax.pmap(
        lambda s, b: eval_step(s, b, config),
        axis_name="devices",
    )

    # Training loop
    best_val_loss = float("inf")
    global_step = 0
    train_rng = np.random.default_rng(42)

    for epoch in range(epochs):
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_steps = 0

        for batch in make_batches(train_data, batch_size, train_rng):
            sharded = shard_batch(batch, n_devices)
            loss, state = p_train_step(state, sharded)
            loss_val = float(loss[0])
            if math.isnan(loss_val) or math.isinf(loss_val):
                print(f"FATAL: loss is {loss_val} at step {global_step}. Stopping training.")
                break

            epoch_loss += loss_val
            epoch_steps += 1
            global_step += 1

            if global_step % 100 == 0:
                avg = epoch_loss / epoch_steps
                print(f"  step {global_step}: loss={loss_val:.4f} (avg={avg:.4f})")
                log_metrics(log_file, global_step, train_loss=loss_val)

        epoch_time = time.time() - epoch_start
        train_avg = epoch_loss / max(epoch_steps, 1)

        # Eval
        val_loss = evaluate(state, val_data, config, p_eval_step, n_devices)

        print(f"Epoch {epoch}: train_loss={train_avg:.4f}, val_loss={val_loss:.4f}, time={epoch_time:.1f}s")
        log_metrics(
            log_file, global_step,
            epoch=epoch,
            train_loss=train_avg,
            val_loss=val_loss,
            epoch_time=epoch_time,
        )

        # Save checkpoint
        save_checkpoint(state, config, run_dir, epoch)
        print(f"  saved {run_dir}/ckpt_{epoch}/")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(state, config, run_dir, "best")
            print(f"  new best! val_loss={val_loss:.4f}")

    print(f"\nTraining complete. Best val_loss={best_val_loss:.4f}")
    print(f"Checkpoints in {run_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Catalyst Transformer")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--data", type=str, required=True, help="Path to tokenized data dir")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer_v3")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--mlp-type", type=str, default="relu2", choices=["swiglu", "relu2"])
    parser.add_argument("--logit-cap", type=float, default=15.0, help="0 to disable")
    parser.add_argument("--no-residual-scalars", action="store_true",
                        help="Disable per-layer residual scalars")
    args = parser.parse_args()

    train(
        depth=args.depth,
        data_path=args.data,
        tokenizer_path=args.tokenizer,
        epochs=args.epochs,
        run_name=args.run_name,
        output_dir=args.output_dir,
        mlp_type=args.mlp_type,
        logit_cap=args.logit_cap,
        use_residual_scalars=not args.no_residual_scalars,
    )


if __name__ == "__main__":
    main()
