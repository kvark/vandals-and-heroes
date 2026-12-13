//! Heroes-vs-vandals reputation: one integer that outlives the session.
//!
//! Native keeps it in a two-line text file in the platform data dir
//! (`VH_REPUTATION_FILE` overrides the path); the web build keeps it in
//! `localStorage`. Unreadable or missing storage just starts from zero.

/// Ridge cache claimed: a full heroes run.
pub const RUN_COMPLETE: i32 = 3;
/// Scrap taken back from a raider.
pub const SCRAP_RECOVERED: i32 = 2;
/// A scrap-hit ram on a vandal (chase proxy or raider).
pub const VANDAL_RAMMED: i32 = 1;
/// A raider got away with the scrap.
pub const SCRAP_LOST: i32 = -3;
/// Ash-Runner's hull was breached.
pub const HULL_BREACH: i32 = -2;

const HEADER: &str = "vandals-and-heroes reputation v1";
#[cfg(target_arch = "wasm32")]
const STORAGE_KEY: &str = "vh-reputation";

pub fn encode(score: i32) -> String {
    format!("{HEADER}\nrep {score}\n")
}

/// Accepts what [`encode`] writes, tolerating blank lines. The first
/// non-blank line must be the v1 header; anything else is ignored.
pub fn decode(text: &str) -> Option<i32> {
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    if lines.next()? != HEADER {
        return None;
    }
    lines.find_map(|line| line.strip_prefix("rep ")?.trim().parse().ok())
}

/// Status line label, always signed: `rep +4`, `rep -2`, `rep +0`.
pub fn label(score: i32) -> String {
    format!("rep {score:+}")
}

/// Platform data file from environment lookups (pure, for tests).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub fn data_path(
    env: impl Fn(&str) -> Option<String>,
    os: &str,
) -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    if let Some(file) = env("VH_REPUTATION_FILE").filter(|f| !f.is_empty()) {
        return Some(PathBuf::from(file));
    }
    let dir = match os {
        "windows" => PathBuf::from(env("APPDATA")?),
        "macos" => PathBuf::from(env("HOME")?).join("Library/Application Support"),
        _ => match env("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
            Some(d) => PathBuf::from(d),
            None => PathBuf::from(env("HOME")?).join(".local/share"),
        },
    };
    Some(dir.join("vandals-and-heroes").join("reputation.txt"))
}

/// Score saved at `path`, if it exists and parses.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_file(path: &std::path::Path) -> Option<i32> {
    decode(&std::fs::read_to_string(path).ok()?)
}

/// Save `score` at `path`, creating its directory.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_file(path: &std::path::Path, score: i32) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Write beside the target, then rename over it, so a crash mid-write
    // never leaves a truncated file.
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, encode(score))?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

pub struct Reputation {
    pub score: i32,
}

impl Reputation {
    pub fn load() -> Self {
        let score = Self::read().unwrap_or(0);
        log::info!("Heroes-vs-vandals reputation loaded: {}", label(score));
        Self { score }
    }

    pub fn add(&mut self, delta: i32, reason: &str) {
        let before = self.score;
        self.score = self.score.saturating_add(delta);
        log::info!(
            "Reputation {} → {} ({delta:+}) — {reason}",
            label(before),
            label(self.score)
        );
        self.write();
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn path() -> Option<std::path::PathBuf> {
        data_path(|k| std::env::var(k).ok(), std::env::consts::OS).or_else(|| {
            Some(std::env::current_exe().ok()?.with_file_name("vh-reputation.txt"))
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read() -> Option<i32> {
        load_file(&Self::path()?)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn write(&self) {
        let Some(path) = Self::path() else { return };
        if let Err(e) = save_file(&path, self.score) {
            log::warn!("Cannot save reputation to {}: {e}", path.display());
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn storage() -> Option<web_sys::Storage> {
        web_sys::window()?.local_storage().ok().flatten()
    }

    #[cfg(target_arch = "wasm32")]
    fn read() -> Option<i32> {
        decode(&Self::storage()?.get_item(STORAGE_KEY).ok()??)
    }

    #[cfg(target_arch = "wasm32")]
    fn write(&self) {
        if Self::storage()
            .and_then(|s| s.set_item(STORAGE_KEY, &encode(self.score)).ok())
            .is_none()
        {
            log::warn!("Cannot save reputation to localStorage");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn encode_decode_round_trips_and_tolerates_hand_edits() {
        for score in [0, 7, -5, i32::MAX, i32::MIN] {
            assert_eq!(decode(&encode(score)), Some(score));
        }
        assert_eq!(decode("\n  vandals-and-heroes reputation v1\n\n  rep  12 \n"), Some(12));
        assert_eq!(decode("\n  rep  12 \n"), None);
        assert_eq!(decode("-3"), None);
        assert_eq!(decode("vandals-and-heroes reputation v2\nrep 4\n"), None);
        assert_eq!(decode(""), None);
        assert_eq!(decode("vandals-and-heroes reputation v1\nrep lots\n"), None);
    }

    #[test]
    fn label_is_always_signed() {
        assert_eq!(label(4), "rep +4");
        assert_eq!(label(-2), "rep -2");
        assert_eq!(label(0), "rep +0");
    }

    #[test]
    fn data_path_prefers_override_then_platform_dirs() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string())
        };
        let tail = PathBuf::from("vandals-and-heroes/reputation.txt");
        assert_eq!(
            data_path(env(&[("VH_REPUTATION_FILE", "/tmp/r.txt"), ("HOME", "/h")]), "linux"),
            Some(PathBuf::from("/tmp/r.txt"))
        );
        assert_eq!(
            data_path(env(&[("HOME", "/h")]), "linux"),
            Some(PathBuf::from("/h/.local/share").join(&tail))
        );
        assert_eq!(
            data_path(env(&[("HOME", "/h"), ("XDG_DATA_HOME", "/x")]), "linux"),
            Some(PathBuf::from("/x").join(&tail))
        );
        assert_eq!(
            data_path(env(&[("HOME", "/h")]), "macos"),
            Some(PathBuf::from("/h/Library/Application Support").join(&tail))
        );
        assert_eq!(
            data_path(env(&[("APPDATA", "C:/a")]), "windows"),
            Some(PathBuf::from("C:/a").join(&tail))
        );
        assert_eq!(data_path(env(&[]), "linux"), None);
    }

    #[test]
    fn file_round_trip_persists_between_sessions() {
        let dir = std::env::temp_dir().join(format!("vh-rep-test-{}", std::process::id()));
        let file = dir.join("nested/reputation.txt");
        assert_eq!(load_file(&file), None);
        save_file(&file, 5).unwrap();
        assert_eq!(load_file(&file), Some(5));
        save_file(&file, -1).unwrap();
        assert_eq!(load_file(&file), Some(-1));
        assert!(!file.with_file_name("reputation.txt.tmp").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
