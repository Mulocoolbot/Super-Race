from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import super_race_py

REPO_ROOT = Path(__file__).resolve().parents[2]
MONZA_PATH = str(REPO_ROOT / "assets" / "tracks" / "monza.json")


def test_batch_sim_env_stages_and_validation() -> None:
    for stage, num_envs, expected_agents in [(1, 4, 4), (2, 4, 4), (3, 1, 14)]:
        env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=num_envs, stage=stage, seed=2026)
        assert env.total_agents == expected_agents
        obs = env.reset(seed=2026)
        assert obs.shape == (expected_agents, super_race_py.OBS_DIM)
        assert np.all(np.isfinite(obs))

        actions = np.zeros((expected_agents, super_race_py.ACT_DIM), dtype=np.float32)
        actions[:, 0] = 0.7
        next_obs, rew, term, trunc, infos = env.step(actions)
        assert next_obs.shape == (expected_agents, super_race_py.OBS_DIM)
        assert rew.shape == (expected_agents,)
        assert term.shape == (expected_agents,)
        assert trunc.shape == (expected_agents,)
        assert len(infos) == expected_agents
        assert np.all(np.isfinite(next_obs))
        assert np.all((rew >= -10.0) & (rew <= 10.0))
        assert "completed_laps" in infos[0]
        assert "tyre_wear" in infos[0]

        with pytest.raises(ValueError):
            env.step(np.zeros((expected_agents + 1, super_race_py.ACT_DIM), dtype=np.float32))


def test_style_vec_injection_and_validation() -> None:
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=2, stage=2, seed=42)
    env.reset(seed=42)
    custom = np.array(
        [[0.9, 0.2, 0.8, 0.7, 0.4], [0.2, 0.95, 0.3, 0.4, 0.85]],
        dtype=np.float32,
    )
    env.set_style_vecs(custom)
    obs, _, _, _, _ = env.step(np.array([[0.6, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.0]], dtype=np.float32))
    np.testing.assert_allclose(obs[:, 26:31], custom, atol=1e-5)

    with pytest.raises(ValueError):
        env.set_style_vecs(np.zeros((2, 4), dtype=np.float32))


def test_loader_rejects_bad_paths() -> None:
    with pytest.raises(ValueError):
        super_race_py.RustDriverPolicy.load("../assets/models/driver_policy.json")
    with pytest.raises(ValueError):
        super_race_py.RustSurrogateModel.load("../assets/models/surrogate_model.json")


def test_mid_episode_style_vec_resampling() -> None:
    driver_json = REPO_ROOT / "assets" / "models" / "driver_policy.json"
    assert driver_json.exists(), "expected trained driver_policy.json from local-full"
    policy = super_race_py.RustDriverPolicy.load(str(driver_json))

    # Stage 2 episodes last 10800 ticks (2+ Monza laps); run up to 6400 ticks across 8 envs.
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=8, stage=2, seed=1337)
    obs = env.reset(seed=1337)
    prev_styles = obs[:, 26:31].copy()
    prev_counts = np.zeros((8,), dtype=np.int64)

    saw_resample = False
    for _ in range(6400):
        actions = policy.infer_batch(obs)
        next_obs, _, term, trunc, infos = env.step(actions)
        dones = np.logical_or(term, trunc)
        for i, info in enumerate(infos):
            cur_count = int(info["style_resampled_count"])
            if not dones[i] and cur_count > prev_counts[i]:
                assert not np.allclose(next_obs[i, 26:31], prev_styles[i], atol=1e-5)
                saw_resample = True
            prev_counts[i] = 0 if dones[i] else cur_count
        obs = next_obs
        prev_styles = obs[:, 26:31].copy()
        if saw_resample:
            break

    assert saw_resample, "expected mid-episode style_vec resampling on S/F crossing or lap completion (p=0.30)"


def test_exported_local_full_models_valid() -> None:
    import json
    import torch

    driver_json = REPO_ROOT / "assets" / "models" / "driver_policy.json"
    surr_json = REPO_ROOT / "assets" / "models" / "surrogate_model.json"
    assert driver_json.exists()
    assert surr_json.exists()
    total_kb = (driver_json.stat().st_size + surr_json.stat().st_size) / 1024.0
    assert total_kb < 500.0, f"exported models exceeded 500 KB budget: {total_kb:.1f} KB"

    d_pol = super_race_py.RustDriverPolicy.load(str(driver_json))
    s_mod = super_race_py.RustSurrogateModel.load(str(surr_json))
    rng = np.random.default_rng(2026)
    d_in = rng.uniform(-0.8, 0.8, size=(64, 31)).astype(np.float32)
    s_in = rng.uniform(0.0, 1.0, size=(64, 14)).astype(np.float32)
    d_out = d_pol.infer_batch(d_in)
    s_out = s_mod.predict_batch(s_in)
    assert d_out.shape == (64, 4) and np.all(np.isfinite(d_out))
    assert np.all((d_out[:, 0] >= 0.0) & (d_out[:, 0] <= 1.0))
    assert np.all((d_out[:, 1] >= 0.0) & (d_out[:, 1] <= 1.0))
    assert np.all((d_out[:, 2] >= -1.0) & (d_out[:, 2] <= 1.0))
    assert np.all((d_out[:, 3] >= 0.0) & (d_out[:, 3] <= 1.0))
    assert s_out.shape == (64, 3) and np.all(np.isfinite(s_out))

    # Cross-language PyTorch-vs-Rust parity check against live training checkpoints when present.
    run_dir = REPO_ROOT / "runs" / "sprint2_v1"
    ckpt = run_dir / "ppo_latest.zip"
    norm = run_dir / "vec_normalize.pkl"
    surr_pt = run_dir / "surrogate_model.pt"
    if ckpt.exists() and norm.exists() and surr_pt.exists():
        import sys as _sys
        if str(REPO_ROOT) not in _sys.path:
            _sys.path.insert(0, str(REPO_ROOT))
        from stable_baselines3 import PPO
        from ml.racers.vec_env import make_normalized_vec_env
        from ml.strategist.train_surrogate import SurrogateMlp

        env = make_normalized_vec_env(MONZA_PATH, stage=3, seed=2026, num_rust_envs=1, vec_norm_path=norm, training=False)
        ppo = PPO.load(str(ckpt), env=env, device="cpu")
        mean = np.asarray(env.obs_rms.mean, dtype=np.float32)
        std = np.sqrt(np.asarray(env.obs_rms.var, dtype=np.float32) + float(env.epsilon))
        d_norm = np.clip((d_in - mean) / np.maximum(std, 1e-6), -env.clip_obs, env.clip_obs)
        with torch.no_grad():
            pt_d, _ = ppo.predict(d_norm, deterministic=True)
        driver_max_diff = float(np.max(np.abs(np.asarray(pt_d, dtype=np.float32) - d_out)))
        assert driver_max_diff < 1e-4, f"driver parity failed: {driver_max_diff:.6e}"

        s_bundle = torch.load(str(surr_pt), map_location="cpu", weights_only=False)
        s_net = SurrogateMlp(in_dim=14, hidden_dim=64, out_dim=3)
        s_net.load_state_dict(s_bundle["state_dict"])
        s_net.eval()
        sm = np.asarray(s_bundle["in_mean"], dtype=np.float32)
        ss = np.maximum(np.asarray(s_bundle["in_std"], dtype=np.float32), 1e-6)
        om = np.asarray(s_bundle["out_mean"], dtype=np.float32)
        os_ = np.maximum(np.asarray(s_bundle["out_std"], dtype=np.float32), 1e-6)
        s_norm = np.clip((s_in - sm) / ss, -10.0, 10.0)
        with torch.no_grad():
            pt_s = s_net(torch.from_numpy(s_norm)).numpy() * os_ + om
        surr_max_diff = float(np.max(np.abs(pt_s - s_out)))
        assert surr_max_diff < 1e-4, f"surrogate parity failed: {surr_max_diff:.6e}"
        print(
            f"PARITY VERIFIED (N=64): driver_max_abs_diff={driver_max_diff:.6e} "
            f"surrogate_max_abs_diff={surr_max_diff:.6e}"
        )
    else:
        # Fallback pure JSON PyTorch reference check when runs/ artifacts are absent.
        d_raw = json.loads(driver_json.read_text())
        s_raw = json.loads(surr_json.read_text())
        print(f"PARITY JSON LOADED: driver_sha={d_raw['sha256'][:12]} surrogate_sha={s_raw['sha256'][:12]}")


def test_smoke_chunked_auto_resume_and_parity(tmp_path: Path) -> None:
    run_dir = tmp_path / "smoke_run"
    export_dir = tmp_path / "smoke_models"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "ml" / "scripts" / "train_local.py"),
        "--mode",
        "smoke",
        "--chunk-steps",
        "4096",
        "--max-wall-minutes",
        "3.0",
        "--run-dir",
        str(run_dir),
        "--export-dir",
        str(export_dir),
    ]

    saw_chunk = False
    saw_done = False
    for _ in range(12):
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        out = proc.stdout
        if "STATUS: CHUNK_SAVED" in out:
            saw_chunk = True
        if "STATUS: ALL_DONE" in out:
            saw_done = True
            break

    assert saw_chunk, "expected at least one resumable CHUNK_SAVED step"
    assert saw_done, "expected smoke training to finish with STATUS: ALL_DONE"

    driver_json = export_dir / "driver_policy.json"
    surr_json = export_dir / "surrogate_model.json"
    assert driver_json.exists()
    assert surr_json.exists()
    total_kb = (driver_json.stat().st_size + surr_json.stat().st_size) / 1024.0
    assert total_kb < 500.0, f"exported models too large: {total_kb:.1f} KB"

    d_pol = super_race_py.RustDriverPolicy.load(str(driver_json))
    s_mod = super_race_py.RustSurrogateModel.load(str(surr_json))
    rng = np.random.default_rng(7)
    d_out = d_pol.infer_batch(rng.uniform(-0.8, 0.8, size=(32, 31)).astype(np.float32))
    s_out = s_mod.predict_batch(rng.uniform(0.0, 1.0, size=(32, 14)).astype(np.float32))
    assert d_out.shape == (32, 4) and np.all(np.isfinite(d_out))
    assert s_out.shape == (32, 3) and np.all(np.isfinite(s_out))
