use std::collections::BTreeMap;
use std::path::Path;

use bevy::prelude::*;
use serde_json::Value;

use crate::settings::LanguageCode;

#[derive(Resource, Debug, Clone)]
pub struct LocalizationStore {
    active: LanguageCode,
    dictionaries: BTreeMap<&'static str, BTreeMap<String, String>>,
    revision: u64,
}

impl LocalizationStore {
    pub fn load_from_assets(assets_root: &Path, active: LanguageCode) -> Result<Self, String> {
        let mut dictionaries = BTreeMap::new();
        for (code, file) in [("id", "locales/id.json"), ("en", "locales/en.json")] {
            let path = assets_root.join(file);
            let raw = std::fs::read_to_string(&path)
                .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("Failed parsing {}: {e}", path.display()))?;
            let mut flat = BTreeMap::new();
            flatten_json(&val, "", &mut flat);
            dictionaries.insert(code, flat);
        }
        Ok(Self {
            active,
            dictionaries,
            revision: 1,
        })
    }

    pub fn active(&self) -> LanguageCode {
        self.active
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn set_language(&mut self, lang: LanguageCode) {
        if self.active != lang {
            self.active = lang;
            self.revision = self.revision.wrapping_add(1);
        }
    }

    pub fn lookup<'a>(&'a self, key: &'a str) -> &'a str {
        self.dictionaries
            .get(self.active.as_str())
            .and_then(|d| d.get(key))
            .map(String::as_str)
            .or_else(|| {
                self.dictionaries
                    .get("en")
                    .and_then(|d| d.get(key))
                    .map(String::as_str)
            })
            .unwrap_or(key)
    }

    pub fn dictionary(&self, code: &str) -> Option<&BTreeMap<String, String>> {
        self.dictionaries.get(code)
    }

    pub fn format_into(
        &self,
        key: &str,
        args: &super::localized_text::LocalizedArgs,
        out: &mut String,
    ) {
        out.clear();
        let template = self.lookup(key);
        if args.is_empty() {
            out.push_str(template);
            return;
        }
        let mut rest = template;
        while let Some(open) = rest.find('{') {
            out.push_str(&rest[..open]);
            let after_open = &rest[open + 1..];
            let Some(close) = after_open.find('}') else {
                out.push_str(&rest[open..]);
                return;
            };
            let name = &after_open[..close];
            if let Some(val) = args.get(name) {
                val.write_to(out);
            } else {
                out.push('{');
                out.push_str(name);
                out.push('}');
            }
            rest = &after_open[close + 1..];
        }
        out.push_str(rest);
    }
}

pub fn flatten_json(value: &Value, prefix: &str, out: &mut BTreeMap<String, String>) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let next = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten_json(v, &next, out);
            }
        }
        Value::String(s) => {
            out.insert(prefix.to_string(), s.clone());
        }
        _ => {}
    }
}

pub fn extract_placeholders(template: &str) -> Vec<String> {
    let mut placeholders = Vec::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('}') else {
            break;
        };
        let name = after_open[..close].trim();
        if !name.is_empty() {
            placeholders.push(name.to_string());
        }
        rest = &after_open[close + 1..];
    }
    placeholders.sort();
    placeholders
}
