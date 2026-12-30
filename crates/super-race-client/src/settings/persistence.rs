use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use super::schema::{UserSettings, MAX_SETTINGS_FILE_BYTES};

pub fn default_settings_path() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("SuperRace")
            .join("settings.json")
    } else {
        PathBuf::from("settings.json")
    }
}

/// Loads `settings.json`, enforcing the 64 KB cap (bounded read), finite clamping, and corrupt-file backup recovery.
pub fn load_settings_from_path(path: &Path) -> UserSettings {
    let meta = match fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        _ => {
            let mut defaults = UserSettings::default();
            defaults.sanitize();
            return defaults;
        }
    };

    if meta.len() > MAX_SETTINGS_FILE_BYTES {
        backup_corrupt_file(path);
        let mut defaults = UserSettings::default();
        defaults.sanitize();
        return defaults;
    }

    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => {
            backup_corrupt_file(path);
            let mut defaults = UserSettings::default();
            defaults.sanitize();
            return defaults;
        }
    };
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_SETTINGS_FILE_BYTES) as usize);
    if file
        .take(MAX_SETTINGS_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() as u64 > MAX_SETTINGS_FILE_BYTES
    {
        backup_corrupt_file(path);
        let mut defaults = UserSettings::default();
        defaults.sanitize();
        return defaults;
    }

    let raw = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => {
            backup_corrupt_file(path);
            let mut defaults = UserSettings::default();
            defaults.sanitize();
            return defaults;
        }
    };

    let has_mirror_field = serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| v.get("graphics")?.get("mirror_reflections").cloned())
        .is_some();

    match serde_json::from_str::<UserSettings>(raw) {
        Ok(mut parsed) => {
            if !has_mirror_field {
                parsed.graphics.mirror_reflections =
                    super::schema::GraphicsSettings::default_mirror_mode_for_preset(
                        parsed.graphics.preset,
                    );
            }
            parsed.sanitize();
            parsed
        }
        Err(_) => {
            backup_corrupt_file(path);
            let mut defaults = UserSettings::default();
            defaults.sanitize();
            defaults
        }
    }
}

/// Atomically writes settings via `<path>.tmp` -> `sync_all()` -> `rename()`, cleaning up temp files on failure.
pub fn save_settings_atomic(path: &Path, settings: &UserSettings) -> std::io::Result<()> {
    let mut sanitized = settings.clone();
    sanitized.sanitize();
    let json = serde_json::to_string_pretty(&sanitized)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("settings.json")
    );
    let tmp_path = path.with_file_name(tmp_name);
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

fn backup_corrupt_file(path: &Path) {
    let bak_name = format!(
        "{}.corrupt.bak",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("settings.json")
    );
    let backup = path.with_file_name(bak_name);
    let _ = fs::rename(path, backup);
}
