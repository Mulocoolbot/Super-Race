use std::fmt::Write;

use bevy::prelude::*;

use super::store::LocalizationStore;

pub const MAX_LOCALIZED_ARGS: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgValue {
    Static(&'static str),
    Int(i32),
    Uint(u32),
    FixedTenths(i32),
    Code([u8; 8], u8),
}

impl ArgValue {
    pub fn from_short_str(s: &str) -> Self {
        let bytes = s.as_bytes();
        let len = bytes.len().min(8);
        let mut buf = [0_u8; 8];
        buf[..len].copy_from_slice(&bytes[..len]);
        Self::Code(buf, len as u8)
    }

    pub fn write_to(&self, out: &mut String) {
        match self {
            Self::Static(s) => out.push_str(s),
            Self::Int(v) => {
                let _ = write!(out, "{v}");
            }
            Self::Uint(v) => {
                let _ = write!(out, "{v}");
            }
            Self::FixedTenths(tenths) => {
                let abs = tenths.abs();
                let sign = if *tenths < 0 { "-" } else { "" };
                let _ = write!(out, "{sign}{}.{}", abs / 10, abs % 10);
            }
            Self::Code(buf, len) => {
                let slice = &buf[..(*len as usize).min(8)];
                if let Ok(s) = std::str::from_utf8(slice) {
                    out.push_str(s);
                }
            }
        }
    }
}

/// Inline fixed-size argument bag for `LocalizedText` (zero heap allocation per HUD frame).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalizedArgs {
    entries: [Option<(&'static str, ArgValue)>; MAX_LOCALIZED_ARGS],
    len: usize,
}

impl LocalizedArgs {
    pub const fn empty() -> Self {
        Self {
            entries: [const { None }; MAX_LOCALIZED_ARGS],
            len: 0,
        }
    }

    pub fn with(mut self, name: &'static str, value: ArgValue) -> Self {
        if self.len < MAX_LOCALIZED_ARGS {
            self.entries[self.len] = Some((name, value));
            self.len += 1;
        }
        self
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, name: &str) -> Option<&ArgValue> {
        for (k, v) in self.entries[..self.len].iter().flatten() {
            if *k == name {
                return Some(v);
            }
        }
        None
    }
}

#[derive(Component, Debug, Clone, PartialEq, Eq)]
pub struct LocalizedText {
    pub key: &'static str,
    pub args: LocalizedArgs,
}

impl LocalizedText {
    pub const fn new(key: &'static str) -> Self {
        Self {
            key,
            args: LocalizedArgs::empty(),
        }
    }

    pub fn with_args(key: &'static str, args: LocalizedArgs) -> Self {
        Self { key, args }
    }
}

pub fn sync_localized_text_system(
    store: Res<LocalizationStore>,
    mut last_rev: Local<u64>,
    mut query: Query<(Ref<LocalizedText>, &mut Text)>,
    mut scratch: Local<String>,
) {
    let lang_changed = store.revision() != *last_rev;
    if lang_changed {
        *last_rev = store.revision();
    }
    for (loc, mut text) in &mut query {
        if lang_changed || loc.is_changed() {
            store.format_into(loc.key, &loc.args, &mut scratch);
            if text.0 != *scratch {
                text.0.clear();
                text.0.push_str(&scratch);
            }
        }
    }
}
