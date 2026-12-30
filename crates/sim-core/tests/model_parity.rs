use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use serde::Deserialize;
use sim_core::{
    load_track_from_path, CarAction, Difficulty, DriverPolicy, DriverScratch, LapPreset,
    MlpActivation, MlpNetwork, MlpScratch, ModelFile, PreRaceStrategist, RaceEngineer,
    RosterManager, SimWorld, SurrogateModel, SurrogateScratch, MAX_HIDDEN_WIDTH, NUM_CARS,
};

struct CountingAllocator;

static COUNT_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_MUTEX: Mutex<()> = Mutex::new(());

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[derive(Debug, Deserialize)]
struct ParitySuite {
    #[serde(default)]
    sha256: Option<String>,
    inputs: Vec<Vec<f32>>,
    expected_outputs: Vec<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct ParityVectorsFile {
    #[serde(default)]
    driver_policy: Option<ParitySuite>,
    #[serde(default)]
    surrogate_model: Option<ParitySuite>,
    #[serde(default)]
    strategist_policy: Option<ParitySuite>,
}

const MAX_ABS_DIFF_TOL: f64 = 1e-4;
const MAX_AVG_MS_PER_STEP: f64 = 0.70;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn sanitize_path(path: PathBuf) -> PathBuf {
    fs::canonicalize(&path).unwrap_or(path)
}

fn resolve_models_dir() -> PathBuf {
    if let Ok(val) = env::var("SUPER_RACE_MODELS_DIR") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return sanitize_path(PathBuf::from(trimmed));
        }
    }
    workspace_root().join("assets").join("models")
}

fn resolve_parity_vectors_path(models_dir: &Path) -> PathBuf {
    if let Ok(val) = env::var("SUPER_RACE_PARITY_VECTORS") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return sanitize_path(PathBuf::from(trimmed));
        }
    }
    models_dir.join("parity_vectors.json")
}

fn find_strategist_path(models_dir: &Path) -> Option<PathBuf> {
    let direct = models_dir.join("strategist_policy.json");
    if direct.is_file() {
        return Some(direct);
    }
    let nested = models_dir.join("strategy").join("strategist_policy.json");
    if nested.is_file() {
        return Some(nested);
    }
    None
}

fn reference_mlp_forward_f64(file: &ModelFile, input: &[f32]) -> Vec<f64> {
    assert_eq!(input.len(), file.input_dim);
    let clip = file.clip_obs as f64;
    let mut act: Vec<f64> = (0..file.input_dim)
        .map(|i| {
            let x = if input[i].is_finite() {
                input[i] as f64
            } else {
                0.0
            };
            let z = (x - file.in_mean[i] as f64) / (file.in_std[i] as f64);
            z.clamp(-clip, clip)
        })
        .collect();

    let activation = match file.activation.as_str() {
        "tanh" => MlpActivation::Tanh,
        "relu" => MlpActivation::Relu,
        other => panic!("unsupported activation {other}"),
    };

    for layer in &file.hidden_layers {
        let out_dim = layer.bias.len();
        let mut next = vec![0.0_f64; out_dim];
        for r in 0..out_dim {
            let mut acc = layer.bias[r] as f64;
            for (c, &x) in act.iter().enumerate() {
                acc += (layer.weights[r][c] as f64) * x;
            }
            next[r] = match activation {
                MlpActivation::Tanh => acc.tanh(),
                MlpActivation::Relu => acc.max(0.0),
            };
        }
        act = next;
    }

    let out_layer = &file.output_layer;
    let mut out = vec![0.0_f64; out_layer.bias.len()];
    for r in 0..out_layer.bias.len() {
        let mut acc = out_layer.bias[r] as f64;
        for (c, &x) in act.iter().enumerate() {
            acc += (out_layer.weights[r][c] as f64) * x;
        }
        out[r] = acc;
    }
    if let (Some(om), Some(os)) = (&file.out_mean, &file.out_std) {
        for i in 0..out.len() {
            out[i] = out[i] * (os[i] as f64) + (om[i] as f64);
        }
    }
    out
}

fn deterministic_inputs(count: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 32) as u32) as f64 / (u32::MAX as f64);
        (bits * 2.0 - 1.0) as f32
    };
    (0..count)
        .map(|_| (0..dim).map(|_| next_f32()).collect())
        .collect()
}

fn assert_outputs_close(label: &str, actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: output len mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let mut max_diff = 0.0_f64;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}: actual[{i}] is non-finite ({a})");
        assert!(e.is_finite(), "{label}: expected[{i}] is non-finite ({e})");
        let diff = (a as f64 - e).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff < MAX_ABS_DIFF_TOL,
        "{label}: max_abs_diff {max_diff:.6e} >= tol {MAX_ABS_DIFF_TOL:.6e}"
    );
    max_diff
}

fn load_model_file(path: &Path) -> ModelFile {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("failed parsing {}: {e}", path.display()))
}

fn check_generic_suite(
    label: &str,
    model_file: &ModelFile,
    net: &MlpNetwork,
    suite: Option<&ParitySuite>,
    fallback_seed: u64,
) -> f64 {
    let mut scratch = MlpScratch::<MAX_HIDDEN_WIDTH>::default();
    let mut out = vec![0.0_f32; model_file.output_dim];
    let mut worst = 0.0_f64;

    if let Some(s) = suite {
        if let Some(ref expected_sha) = s.sha256 {
            assert!(
                expected_sha.eq_ignore_ascii_case(net.sha256()),
                "{label}: sha256 mismatch (vectors={expected_sha}, model={})",
                net.sha256()
            );
        }
        assert_eq!(
            s.inputs.len(),
            s.expected_outputs.len(),
            "{label}: inputs/expected_outputs length mismatch"
        );
        assert!(
            !s.inputs.is_empty(),
            "{label}: parity vector suite is empty"
        );
        for (idx, (inp, exp)) in s.inputs.iter().zip(s.expected_outputs.iter()).enumerate() {
            assert_eq!(
                inp.len(),
                model_file.input_dim,
                "{label}[{idx}]: input dim mismatch"
            );
            net.forward_into(inp, &mut out, &mut scratch);
            let exp_f64: Vec<f64> = exp.iter().map(|&v| v as f64).collect();
            worst = worst.max(assert_outputs_close(
                &format!("{label}[{idx}]"),
                &out,
                &exp_f64,
            ));
        }
    } else {
        let inputs = deterministic_inputs(64, model_file.input_dim, fallback_seed);
        for (idx, inp) in inputs.iter().enumerate() {
            net.forward_into(inp, &mut out, &mut scratch);
            let exp_f64 = reference_mlp_forward_f64(model_file, inp);
            worst = worst.max(assert_outputs_close(
                &format!("{label}_ref64[{idx}]"),
                &out,
                &exp_f64,
            ));
        }
    }
    worst
}

#[test]
fn model_parity_and_step_latency_gate() {
    let _guard = TEST_MUTEX.lock().expect("lock test mutex");
    let models_dir = resolve_models_dir();
    let vectors_path = resolve_parity_vectors_path(&models_dir);

    let driver_path = models_dir.join("driver_policy.json");
    let surrogate_path = models_dir.join("surrogate_model.json");
    assert!(
        driver_path.is_file(),
        "missing driver_policy.json at {}",
        driver_path.display()
    );
    assert!(
        surrogate_path.is_file(),
        "missing surrogate_model.json at {}",
        surrogate_path.display()
    );

    let vectors: Option<ParityVectorsFile> = if vectors_path.is_file() {
        let txt = fs::read_to_string(&vectors_path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", vectors_path.display()));
        Some(
            serde_json::from_str(&txt)
                .unwrap_or_else(|e| panic!("failed parsing {}: {e}", vectors_path.display())),
        )
    } else {
        None
    };

    let driver_file = load_model_file(&driver_path);
    let driver_net = MlpNetwork::from_model_file(
        driver_file.clone(),
        "driver_policy",
        driver_file.input_dim,
        driver_file.output_dim,
        MAX_HIDDEN_WIDTH,
    )
    .expect("load driver MlpNetwork");
    let driver_policy = DriverPolicy::load_from_path(&driver_path).expect("load DriverPolicy");
    let driver_max_diff = check_generic_suite(
        "driver_policy",
        &driver_file,
        &driver_net,
        vectors.as_ref().and_then(|v| v.driver_policy.as_ref()),
        0xD14E_2026_0001,
    );

    let surrogate_file = load_model_file(&surrogate_path);
    let surrogate_net = MlpNetwork::from_model_file(
        surrogate_file.clone(),
        "surrogate_model",
        surrogate_file.input_dim,
        surrogate_file.output_dim,
        64,
    )
    .expect("load surrogate MlpNetwork");
    let surrogate_model =
        SurrogateModel::load_from_path(&surrogate_path).expect("load SurrogateModel");
    let surrogate_max_diff = check_generic_suite(
        "surrogate_model",
        &surrogate_file,
        &surrogate_net,
        vectors.as_ref().and_then(|v| v.surrogate_model.as_ref()),
        0x5012_2026_0002,
    );

    let mut strategist_max_diff: Option<f64> = None;
    if let Some(strat_path) = find_strategist_path(&models_dir) {
        let strat_file = load_model_file(&strat_path);
        let strat_net = MlpNetwork::from_model_file(
            strat_file.clone(),
            &strat_file.model_type,
            strat_file.input_dim,
            strat_file.output_dim,
            MAX_HIDDEN_WIDTH,
        )
        .expect("load strategist MlpNetwork");
        let diff = check_generic_suite(
            "strategist_policy",
            &strat_file,
            &strat_net,
            vectors.as_ref().and_then(|v| v.strategist_policy.as_ref()),
            0x57AA_2026_0003,
        );
        strategist_max_diff = Some(diff);
    }

    let track_path = workspace_root()
        .join("assets")
        .join("tracks")
        .join("monza.json");
    let track = load_track_from_path(&track_path).expect("load monza.json");
    let roster = RosterManager::default_f1_roster()
        .resolve_grid(None, None)
        .expect("resolve roster");
    let styles: [[f32; 5]; NUM_CARS] = std::array::from_fn(|i| roster[i].base_style_vec);
    let grid_pos: [u8; NUM_CARS] = std::array::from_fn(|i| (i + 1) as u8);
    let mut world = SimWorld::new(track.clone(), 202645);
    let plans = PreRaceStrategist::plan_grid(
        Difficulty::Hard,
        &track,
        35.0,
        0.0,
        &world.weather().radar,
        LapPreset::Laps10,
        10,
        &styles,
        &grid_pos,
        Some(&surrogate_model),
        202645,
    );
    let mut engineer = RaceEngineer::new(Difficulty::Hard, plans, 0, track.pit_loss_sec);
    let mut d_scratch = DriverScratch::default();
    let mut s_scratch = SurrogateScratch::default();
    let mut frame = world.snapshot_telemetry();
    let mut actions = [CarAction::default(); NUM_CARS];

    for _ in 0..60 {
        for (i, slot) in actions.iter_mut().enumerate() {
            let obs = world.observe_car(i);
            *slot = driver_policy.infer(&obs, &mut d_scratch);
        }
        world.step_into(&actions, &mut frame);
        let _ = frame.compute_broadcast_drama();
    }

    const BENCH_STEPS: usize = 300;
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    let started = Instant::now();
    for _ in 0..BENCH_STEPS {
        world.step_ai_into(
            &driver_policy,
            &mut d_scratch,
            Some(&mut engineer),
            Some(&surrogate_model),
            Some(&mut s_scratch),
            &mut frame,
        );
        let _ = frame.compute_broadcast_drama();
    }
    let elapsed = started.elapsed();
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    let avg_ms = (elapsed.as_secs_f64() * 1000.0) / BENCH_STEPS as f64;
    println!(
        "model_parity driver_diff={driver_max_diff:.3e} surrogate_diff={surrogate_max_diff:.3e} \
         strategist_diff={strategist_max_diff:?} avg_ms_per_step={avg_ms:.4} allocs={allocs} \
         vectors_source={}",
        if vectors.is_some() {
            vectors_path.display().to_string()
        } else {
            "f64-reference-fallback".to_string()
        }
    );

    assert_eq!(
        allocs, 0,
        "inference + step_ai_into allocated {allocs} times during {BENCH_STEPS} ticks"
    );
    if cfg!(not(debug_assertions)) {
        assert!(
            avg_ms < MAX_AVG_MS_PER_STEP,
            "average inference + step_ai_into latency {avg_ms:.4} ms exceeded {MAX_AVG_MS_PER_STEP:.2} ms/step"
        );
    }
}
