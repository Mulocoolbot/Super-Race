from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.racers.ppo_trainer import WallTimeStopCallback, create_ppo_model, load_or_transfer_ppo
from ml.racers.vec_env import make_normalized_vec_env
from ml.scripts.export_weights import export_driver_policy, export_surrogate_model
from ml.strategist.collect_data import collect_surrogate_dataset
from ml.strategist.train_surrogate import train_surrogate_model

SCHEDULES: Dict[str, Dict[str, int]] = {
    "smoke": {
        "stage1": 8_192,
        "stage2": 8_192,
        "stage3": 8_192,
        "surrogate_episodes": 10,
    },
    "local-full": {
        "stage1": 300_000,
        "stage2": 500_000,
        "stage3": 600_000,
        "surrogate_episodes": 200,
    },
    "cloud-full": {
        "stage1": 2_000_000,
        "stage2": 3_000_000,
        "stage3": 4_000_000,
        "surrogate_episodes": 1_000,
    },
}


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_state(state_path: Path, mode: str) -> Dict[str, Any]:
    if state_path.exists():
        with state_path.open("r", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("mode") == mode:
            return state
    return {
        "mode": mode,
        "stage": 1,
        "steps_done": {"1": 0, "2": 0, "3": 0},
        "league_pool": [],
        "chunks_completed": 0,
        "surrogate_done": False,
        "exported": False,
        "last_driver_parity": None,
        "last_surrogate_parity": None,
    }


def save_ppo_and_vecnorm_atomic(model: Any, env: Any, ckpt_path: Path, norm_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = ckpt_path.with_name(ckpt_path.stem + ".tmp.zip")
    model.save(str(tmp_zip))
    os.replace(tmp_zip, ckpt_path)

    tmp_pkl = norm_path.with_name(norm_path.name + ".tmp")
    env.save(str(tmp_pkl))
    os.replace(tmp_pkl, norm_path)


def run_chunk(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    export_dir = Path(args.export_dir)
    track_path = REPO_ROOT / "assets" / "tracks" / "monza.json"
    league_dir = run_dir / "league_pool"
    state_path = run_dir / "train_state.json"
    ckpt_path = run_dir / "ppo_latest.zip"
    norm_path = run_dir / "vec_normalize.pkl"
    driver_out = export_dir / "driver_policy.json"
    surrogate_out = export_dir / "surrogate_model.json"

    run_dir.mkdir(parents=True, exist_ok=True)
    league_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    schedule = SCHEDULES[args.mode]
    state = load_state(state_path, args.mode)

    if state.get("exported", False) and driver_out.exists() and surrogate_out.exists():
        print("STATUS: ALL_DONE")
        return 0

    stage = int(state["stage"])
    if stage <= 3:
        target = int(schedule[f"stage{stage}"])
        done = int(state["steps_done"][str(stage)])
        remaining = max(0, target - done)
        budget = min(int(args.chunk_steps), remaining)

        league_paths: List[str] = [p for p in state.get("league_pool", []) if Path(p).exists()]
        num_rust_envs = 1 if stage == 3 else 8
        # Preserve VecNormalize obs_rms seamlessly across all stages including Stage 2 -> Stage 3.
        load_norm = norm_path if norm_path.exists() else None
        env = make_normalized_vec_env(
            track_path=track_path,
            stage=stage,
            seed=2026 + stage * 100 + state.get("chunks_completed", 0),
            num_rust_envs=num_rust_envs,
            league_policy_paths=league_paths if stage == 3 else None,
            vec_norm_path=load_norm,
            training=True,
        )

        if ckpt_path.exists():
            model = load_or_transfer_ppo(str(ckpt_path), env, stage)
        else:
            model = create_ppo_model(
                env,
                stage=stage,
                seed=2026,
                warmstart=(stage == 1 and args.mode != "smoke"),
                track_path=str(track_path),
            )

        if budget > 0:
            cb = WallTimeStopCallback(max_wall_minutes=args.max_wall_minutes)
            before_steps = int(model.num_timesteps)
            t0 = time.monotonic()
            model.learn(total_timesteps=budget, reset_num_timesteps=False, callback=cb)
            elapsed = time.monotonic() - t0
            delta = max(0, int(model.num_timesteps) - before_steps)
            done = min(target, done + delta)
            state["steps_done"][str(stage)] = done
            state["chunks_completed"] = int(state.get("chunks_completed", 0)) + 1
            save_ppo_and_vecnorm_atomic(model, env, ckpt_path, norm_path)
            print(
                f"Chunk finished: stage={stage} +{delta} steps ({done}/{target}) in {elapsed:.1f}s"
            )

        # Save league snapshots at end of Stage 2 and after each Stage 3 chunk.
        if (stage == 2 and done >= target) or stage == 3:
            snap_name = f"stage{stage}_step{done}.json"
            snap_path = league_dir / snap_name
            export_driver_policy(model, env, snap_path, verify_parity=False)
            if str(snap_path) not in league_paths:
                league_paths.append(str(snap_path))
            # Retain the 8 most recent snapshots in league pool.
            state["league_pool"] = league_paths[-8:]

        if done >= target:
            if stage < 3:
                state["stage"] = stage + 1
                atomic_write_json(state_path, state)
                print(f"STATUS: CHUNK_SAVED stage={stage} steps={done}/{target}")
                return 0
            # Stage 3 complete -> move directly to surrogate & export below.
            state["stage"] = 4
            atomic_write_json(state_path, state)
        else:
            atomic_write_json(state_path, state)
            print(f"STATUS: CHUNK_SAVED stage={stage} steps={done}/{target}")
            return 0

    # Stage 4: Export final driver policy, collect surrogate rollouts, train & export surrogate.
    stage3_env = make_normalized_vec_env(
        track_path=track_path,
        stage=3,
        seed=2026,
        num_rust_envs=1,
        vec_norm_path=norm_path if norm_path.exists() else None,
        training=False,
    )
    model = load_or_transfer_ppo(str(ckpt_path), stage3_env, stage=3)
    driver_parity = export_driver_policy(model, stage3_env, driver_out, verify_parity=True)
    state["last_driver_parity"] = float(driver_parity)

    episodes = int(schedule["surrogate_episodes"])
    x_data, y_data = collect_surrogate_dataset(
        track_path=track_path,
        driver_policy_path=driver_out,
        num_episodes=episodes,
        seed=9001,
    )
    epochs = 60 if args.mode == "smoke" else 160
    surrogate_bundle = train_surrogate_model(
        x_data,
        y_data,
        epochs=epochs,
        batch_size=32,
        save_pt_path=run_dir / "surrogate_model.pt",
    )
    surrogate_parity = export_surrogate_model(
        surrogate_bundle,
        surrogate_out,
        clip_obs=10.0,
        verify_parity=True,
    )
    state["surrogate_done"] = True
    state["exported"] = True
    state["last_surrogate_parity"] = float(surrogate_parity)
    atomic_write_json(state_path, state)

    driver_kb = driver_out.stat().st_size / 1024.0
    surr_kb = surrogate_out.stat().st_size / 1024.0
    print(
        f"Exported driver_policy.json ({driver_kb:.1f} KB, parity={driver_parity:.2e}) "
        f"and surrogate_model.json ({surr_kb:.1f} KB, parity={surrogate_parity:.2e}, mse={surrogate_bundle['train_mse']:.4f})"
    )
    print("STATUS: ALL_DONE")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunked auto-resume PPO + Surrogate trainer")
    parser.add_argument(
        "--mode",
        choices=["smoke", "local-full", "cloud-full"],
        default="local-full",
    )
    parser.add_argument("--chunk-steps", type=int, default=150_000)
    parser.add_argument("--max-wall-minutes", type=float, default=5.0)
    parser.add_argument("--run-dir", type=str, default="runs/sprint2_v1")
    parser.add_argument("--export-dir", type=str, default="assets/models")
    args = parser.parse_args()
    return run_chunk(args)


if __name__ == "__main__":
    raise SystemExit(main())
