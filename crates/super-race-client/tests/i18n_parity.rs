use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde_json::Value;
use super_race_client::i18n::{
    extract_placeholders, flatten_json, ArgValue, LocalizationStore, LocalizedArgs,
};
use super_race_client::settings::LanguageCode;

fn assets_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .join("assets")
}

#[test]
fn i18n_dictionary_full_parity_and_placeholders() {
    let assets = assets_dir();
    let id_raw = fs::read_to_string(assets.join("locales/id.json")).expect("read id.json");
    let en_raw = fs::read_to_string(assets.join("locales/en.json")).expect("read en.json");

    let id_val: Value = serde_json::from_str(&id_raw).expect("parse id.json");
    let en_val: Value = serde_json::from_str(&en_raw).expect("parse en.json");

    let mut id_flat = BTreeMap::new();
    let mut en_flat = BTreeMap::new();
    flatten_json(&id_val, "", &mut id_flat);
    flatten_json(&en_val, "", &mut en_flat);

    let id_keys: BTreeSet<_> = id_flat.keys().cloned().collect();
    let en_keys: BTreeSet<_> = en_flat.keys().cloned().collect();
    assert_eq!(
        id_keys, en_keys,
        "id.json and en.json dot-notation keys diverged"
    );
    assert!(!id_keys.is_empty(), "locale dictionaries must not be empty");

    for (key, val_id) in &id_flat {
        let val_en = &en_flat[key];
        assert!(!val_id.trim().is_empty(), "empty id value for key {key}");
        assert!(!val_en.trim().is_empty(), "empty en value for key {key}");
        assert_eq!(
            extract_placeholders(val_id),
            extract_placeholders(val_en),
            "placeholder token mismatch for key {key}"
        );
        for (lang, text) in [("id", val_id), ("en", val_en)] {
            assert!(
                text.chars().all(|c| (c as u32) < 0x1F300),
                "decorative emoji detected in {lang}:{key} -> {text}"
            );
        }
    }

    println!(
        "i18n_parity: verified {} dot-notation keys (100% parity id.json <-> en.json)",
        id_keys.len()
    );
}

#[test]
fn i18n_store_runtime_switch_and_formatting() {
    let assets = assets_dir();
    let mut store =
        LocalizationStore::load_from_assets(&assets, LanguageCode::Id).expect("load store");
    let rev_id = store.revision();
    let title_id = store.lookup("home.quick_race").to_string();

    store.set_language(LanguageCode::En);
    assert!(store.revision() > rev_id);
    let title_en = store.lookup("home.quick_race").to_string();
    assert_ne!(title_id, title_en);

    let args = LocalizedArgs::empty()
        .with("current", ArgValue::Uint(3))
        .with("total", ArgValue::Uint(10));
    let mut out = String::new();
    store.format_into("hud.lap_counter", &args, &mut out);
    assert!(
        out.contains('3') && out.contains("10"),
        "unexpected formatted lap: {out}"
    );

    store.set_language(LanguageCode::Id);
    let mut out_id = String::new();
    store.format_into("hud.lap_counter", &args, &mut out_id);
    assert!(
        out_id.contains('3') && out_id.contains("10"),
        "unexpected formatted id lap: {out_id}"
    );
}

#[test]
fn ui_sources_have_zero_hardcoded_text_literals() {
    let assets = assets_dir();
    let id_val: Value =
        serde_json::from_str(&fs::read_to_string(assets.join("locales/id.json")).unwrap()).unwrap();
    let mut id_flat = BTreeMap::new();
    flatten_json(&id_val, "", &mut id_flat);
    let id_keys: BTreeSet<_> = id_flat.keys().cloned().collect();
    let allowed_arg_names: BTreeSet<&str> = [
        "value", "current", "total", "pos", "speed", "temp", "count", "laps", "length", "alt",
        "offset", "prob", "lap", "round", "pts", "gap", "bias", "num", "code", "scale", "sector",
    ]
    .into_iter()
    .collect();

    let allowed_cockpit_tech: BTreeSet<&str> = [
        "shaders/visor_rain.wgsl",
        "models/3d/cockpit_fpv_hero.glb#Scene0",
        "wheel_mfd_rt",
        "mirror_rt",
    ]
    .into_iter()
    .collect();

    let mut scanned = 0usize;
    for dir_name in ["src/ui", "src/cockpit"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir_name);
        for entry in fs::read_dir(&dir).expect("read source dir") {
            let path = entry.expect("entry").path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            scanned += 1;
            let src = fs::read_to_string(&path).expect("read source file");
            for (line_idx, line) in src.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.starts_with("//") {
                    continue;
                }
                let mut rest = trimmed;
                while let Some(q1) = rest.find('"') {
                    let after = &rest[q1 + 1..];
                    let Some(q2) = after.find('"') else { break };
                    let lit = &after[..q2];
                    rest = &after[q2 + 1..];
                    if lit.is_empty() {
                        continue;
                    }
                    assert!(
                        id_keys.contains(lit)
                            || allowed_arg_names.contains(lit)
                            || (dir_name == "src/cockpit" && allowed_cockpit_tech.contains(lit)),
                        "Hardcoded UI literal '{lit}' at {}:{}",
                        path.display(),
                        line_idx + 1
                    );
                }
            }
        }
    }
    println!("i18n_parity: scanned {scanned} UI/cockpit source files -> 0 hardcoded literals");
}
