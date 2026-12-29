use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use bevy::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
pub struct AssetResolutionError {
    pub checked_paths: Vec<PathBuf>,
}

impl std::fmt::Display for AssetResolutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Unable to locate Super Race assets directory. Checked:")?;
        for p in &self.checked_paths {
            write!(f, "\n  - {}", p.display())?;
        }
        Ok(())
    }
}

impl std::error::Error for AssetResolutionError {}

/// Resolves the runtime `assets/` root using the strict macOS priority chain:
/// 1. `SUPER_RACE_ASSETS_DIR`
/// 2. `<exe_dir>/../Resources/assets` (macOS `.app` bundle)
/// 3. `./assets` or walking ancestors of `<exe_dir>` to `<workspace_root>/assets`.
pub fn resolve_assets_dir() -> Result<PathBuf, AssetResolutionError> {
    let mut checked = Vec::new();

    if let Ok(override_dir) = std::env::var("SUPER_RACE_ASSETS_DIR") {
        if !override_dir.trim().is_empty() {
            let p = PathBuf::from(override_dir);
            if p.is_dir() {
                return Ok(p);
            }
            checked.push(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let bundle_assets = exe_dir.join("..").join("Resources").join("assets");
            if bundle_assets.is_dir() {
                return Ok(bundle_assets);
            }
            checked.push(bundle_assets);
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        let cwd_assets = cwd.join("assets");
        if cwd_assets.is_dir() {
            return Ok(cwd_assets);
        }
        checked.push(cwd_assets);
    }

    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..8 {
            let Some(dir) = cur else { break };
            let candidate = dir.join("assets");
            if candidate.is_dir() {
                return Ok(candidate);
            }
            checked.push(candidate);
            cur = dir.parent();
        }
    }

    Err(AssetResolutionError {
        checked_paths: checked,
    })
}

#[derive(Debug, Clone, Deserialize)]
pub struct SectorManifestEntry {
    pub name: String,
    pub sector_id: u16,
    pub s_start: f32,
    pub s_end: f32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub triangles: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelManifestEntry {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    pub triangles: u32,
    pub node_count: usize,
    #[serde(default)]
    pub nodes: Vec<String>,
    #[serde(default)]
    pub sectors: Vec<SectorManifestEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LiveryManifestEntry {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssetManifest {
    pub schema_version: u32,
    pub blender_version: String,
    pub models: BTreeMap<String, ModelManifestEntry>,
    pub liveries: BTreeMap<String, LiveryManifestEntry>,
}

impl AssetManifest {
    pub fn load(assets_root: &Path) -> Result<Self, String> {
        let path = assets_root.join("models/3d/asset_manifest.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("Failed parsing {}: {e}", path.display()))
    }

    pub fn verify_sha256(&self, assets_root: &Path) -> Result<(), String> {
        for (name, entry) in &self.models {
            let full = assets_root.join(&entry.file);
            let actual = sha256_file(&full)
                .map_err(|e| format!("Missing model {name} ({}): {e}", full.display()))?;
            if actual != entry.sha256 {
                return Err(format!(
                    "SHA-256 mismatch for {name}: expected {}, got {actual}",
                    entry.sha256
                ));
            }
        }
        for (name, entry) in &self.liveries {
            let full = assets_root.join(&entry.file);
            let actual = sha256_file(&full)
                .map_err(|e| format!("Missing livery {name} ({}): {e}", full.display()))?;
            if actual != entry.sha256 {
                return Err(format!(
                    "SHA-256 mismatch for livery {name}: expected {}, got {actual}",
                    entry.sha256
                ));
            }
        }
        Ok(())
    }
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

#[derive(Resource, Debug, Clone)]
pub struct ResolvedAssets {
    pub root: PathBuf,
    pub manifest: Option<AssetManifest>,
}

pub struct AssetLoaderPlugin;

impl Plugin for AssetLoaderPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<ResolvedAssets>() {
            let root = resolve_assets_dir().unwrap_or_else(|e| panic!("{e}"));
            let manifest = AssetManifest::load(&root).ok();
            app.insert_resource(ResolvedAssets { root, manifest });
        }
    }
}
