//! User configuration persistence
//!
//! Stores user preferences (like default model) in the colgrep config directory
//! (`$XDG_CONFIG_HOME/colgrep/config.json`, or platform default).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[cfg(feature = "_cuda")]
use crate::acceleration::env_acceleration_mode_lossy;
use crate::acceleration::AccelerationMode;
use crate::color::ColorChoice;
use crate::index::paths::get_colgrep_data_dir;

const CONFIG_FILE: &str = "config.json";

/// Default pool factor for embedding compression: 2 (2x compression)
pub const DEFAULT_POOL_FACTOR: usize = 2;
/// Default parser recursion depth guard.
pub const DEFAULT_MAX_RECURSION_DEPTH: usize = 1024;

/// Default batch size per encoding session for CPU
/// Testing shows batch_size=1 gives best performance with parallel sessions on CPU
pub const DEFAULT_BATCH_SIZE_CPU: usize = 1;

/// Default batch size per encoding session for GPU (CUDA)
/// With 1 session, larger batch size (64) is optimal for GPU throughput
pub const DEFAULT_BATCH_SIZE_GPU: usize = 64;

/// Default batch size - use GPU default when CUDA is enabled AND available, CPU otherwise
/// Note: At compile time we set the GPU default, but at runtime we check cuDNN availability
#[cfg(feature = "_cuda")]
pub const DEFAULT_BATCH_SIZE: usize = DEFAULT_BATCH_SIZE_GPU;
#[cfg(not(feature = "_cuda"))]
pub const DEFAULT_BATCH_SIZE: usize = DEFAULT_BATCH_SIZE_CPU;

/// Get the effective default batch size at runtime.
/// When CUDA feature is enabled but cuDNN is not available, returns CPU default.
#[cfg(feature = "_cuda")]
pub fn get_default_batch_size() -> usize {
    match env_acceleration_mode_lossy() {
        AccelerationMode::ForceCpu => DEFAULT_BATCH_SIZE_CPU,
        AccelerationMode::ForceGpu => DEFAULT_BATCH_SIZE_GPU,
        AccelerationMode::Auto => {
            if crate::onnx_runtime::is_cudnn_available() {
                DEFAULT_BATCH_SIZE_GPU
            } else {
                DEFAULT_BATCH_SIZE_CPU
            }
        }
    }
}

#[cfg(not(feature = "_cuda"))]
pub fn get_default_batch_size() -> usize {
    DEFAULT_BATCH_SIZE_CPU
}

pub fn get_default_cpu_parallel_sessions() -> usize {
    let cpu_count = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(16);
    cpu_count.min(MAX_PARALLEL_SESSIONS_CPU)
}

/// Get the effective default parallel sessions at runtime.
/// When CUDA feature is enabled but cuDNN is not available, returns CPU default.
#[cfg(feature = "_cuda")]
pub fn get_default_parallel_sessions() -> usize {
    match env_acceleration_mode_lossy() {
        AccelerationMode::ForceCpu => get_default_cpu_parallel_sessions(),
        AccelerationMode::ForceGpu => DEFAULT_PARALLEL_SESSIONS_GPU,
        AccelerationMode::Auto => {
            if crate::onnx_runtime::is_cudnn_available() {
                DEFAULT_PARALLEL_SESSIONS_GPU
            } else {
                get_default_cpu_parallel_sessions()
            }
        }
    }
}

#[cfg(not(feature = "_cuda"))]
pub fn get_default_parallel_sessions() -> usize {
    get_default_cpu_parallel_sessions()
}

/// Default number of parallel sessions for GPU (CUDA)
/// Using 1 session with larger batch is optimal for CUDA to minimize session creation overhead
/// The GPU handles batched inference more efficiently than multiple parallel sessions
pub const DEFAULT_PARALLEL_SESSIONS_GPU: usize = 1;

/// Maximum number of parallel sessions for CPU.
/// Benchmarking shows 16 sessions provides the best balance on modern systems:
/// - Good encoding parallelism
/// - Low session creation overhead
/// - Works well on systems with 8-32+ cores
///
/// The actual number used is `min(cpu_count, MAX_PARALLEL_SESSIONS_CPU)`.
pub const MAX_PARALLEL_SESSIONS_CPU: usize = 16;

/// Maximum intra-op threads for single-session search mode.
/// For ONNX intra-op parallelism, 8-16 threads is typically optimal.
/// Beyond that, thread synchronization overhead outweighs benefits.
/// This caps search query encoding threads on high-core-count systems.
pub const MAX_INTRA_OP_THREADS: usize = 16;

/// What the coding-agent hooks (Claude Code) tell the assistant to search with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HookMode {
    /// Plain `colgrep` for names and patterns, and `colgrep --agent` (once installed) as a
    /// first step for questions about behaviour.
    #[default]
    Hybrid,
    /// `colgrep --agent` as the search tool, once installed (plain `colgrep` until then).
    Agent,
    /// Plain `colgrep` only; the hooks never mention `colgrep --agent`.
    Colgrep,
}

impl HookMode {
    pub fn as_str(self) -> &'static str {
        match self {
            HookMode::Hybrid => "hybrid",
            HookMode::Agent => "agent",
            HookMode::Colgrep => "colgrep",
        }
    }
}

impl std::str::FromStr for HookMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "hybrid" => Ok(HookMode::Hybrid),
            "agent" => Ok(HookMode::Agent),
            "colgrep" => Ok(HookMode::Colgrep),
            other => Err(format!(
                "unknown hook mode `{other}` (expected hybrid, agent or colgrep)"
            )),
        }
    }
}

/// User configuration stored in the colgrep data directory
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Config {
    /// Default model to use (HuggingFace model ID or local path)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,

    /// Settings of the code-localization agent (`colgrep --agent`)
    #[serde(
        default,
        skip_serializing_if = "colgrep_agent::config::AgentSettings::is_empty"
    )]
    pub agent: colgrep_agent::config::AgentSettings,

    /// Execution acceleration mode override (`force-cpu`, `force-gpu`, or unset for `auto`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acceleration: Option<AccelerationMode>,

    /// Default color output preference (`auto`, `always`, `never`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<ColorChoice>,

    /// Default number of results (-k)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_k: Option<usize>,

    /// Default number of context lines (-n)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_n: Option<usize>,

    /// Use full-precision (FP32) model instead of INT8 quantized
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fp32: Option<bool>,

    /// Stable directory for CoreML's compiled-model cache (issue #129). When set,
    /// CoreML writes its compiled model bundle here instead of `$TMPDIR`, which on
    /// some macOS setups is rootless-restricted and breaks model loading. Unset by
    /// default, preserving the standard temp-dir behavior.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coreml_cache_dir: Option<String>,

    /// Pool factor for embedding compression (default: 2)
    /// Higher values = fewer embeddings = faster search but less precision
    /// Set to 1 to disable pooling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_factor: Option<usize>,

    /// Number of parallel ONNX sessions for encoding (default: CPU count)
    /// More sessions = faster encoding on multi-core systems
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_sessions: Option<usize>,

    /// Batch size per encoding session (default: 1)
    /// Smaller batches work better with parallel sessions
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,

    /// Verbose output mode (default: false)
    /// When false, shows compact output: filepath:lines (score: X.XX)
    /// When true, shows full content grouped by file with syntax highlighting
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbose: Option<bool>,

    /// Maximum recursion depth for parser/analysis AST walks (default: 1024)
    /// Protects against pathological files that would otherwise overflow the stack.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_recursion_depth: Option<usize>,

    /// Show relative paths in search output (default: true = relative paths)
    /// When true, file paths are displayed relative to the current working directory
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative_paths: Option<bool>,

    /// Enable hybrid search (FTS5 keyword + ColBERT semantic fused with RRF).
    /// Default: true (enabled). Set to false to use pure semantic search.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid_search: Option<bool>,

    /// What the coding-agent hooks tell the assistant to search with (default: hybrid)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hook_mode: Option<HookMode>,

    /// Hybrid search alpha: balance between keyword (0.0) and semantic (1.0).
    /// Default: 0.75 (favors semantic).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid_alpha: Option<f32>,

    /// Store document embeddings as packed 1-bit signs (asymmetric binary
    /// quantization) instead of residual codes. Default: false. Indexes are
    /// ~4x smaller and searches faster, at a small ranking-quality cost.
    /// Changing this setting re-embeds existing indexes on their next update.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary: Option<bool>,

    /// Extra directory/file patterns to ignore during indexing (on top of defaults)
    /// e.g., ["generated", "*.pb.go", "migrations"]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_ignore: Vec<String>,

    /// Patterns to force-include even if they would be ignored by defaults
    /// e.g., [".vscode", "build/generated", "vendor/internal"]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub force_include: Vec<String>,

    /// Per-project force-included directories: indexed as part of the project
    /// even though its walk rules exclude them (most often a .gitignore entry —
    /// dataset corpora, build outputs). The directory counterpart of the
    /// `force_include` patterns above, and the only form that overrides
    /// gitignore. Keyed by the canonical project root; values are root-relative
    /// directory paths. Registered by `colgrep init` on an excluded directory
    /// or `colgrep settings --force-include <dir>`, and consulted on every
    /// scan, so registrations survive incremental updates, full rebuilds
    /// (including index-format bumps on upgrade) and `colgrep clear`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub force_include_dirs: BTreeMap<String, Vec<String>>,
}

impl Config {
    /// Load config from the colgrep config directory, falling back to the legacy
    /// data-directory location for pre-XDG installs.
    /// Returns default config if neither file exists.
    pub fn load() -> Result<Self> {
        let path = get_config_path()?;
        let load_path = if path.exists() {
            path
        } else {
            match get_legacy_config_path() {
                Ok(legacy) if legacy != path && legacy.exists() => legacy,
                _ => return Ok(Self::default()),
            }
        };

        let content = fs::read_to_string(&load_path)
            .with_context(|| format!("Failed to read config from {}", load_path.display()))?;
        let config: Config = serde_json::from_str(&content)
            .with_context(|| format!("Failed to parse config from {}", load_path.display()))?;
        Ok(config)
    }

    /// Save config to the colgrep config directory (`$XDG_CONFIG_HOME/colgrep/config.json`)
    pub fn save(&self) -> Result<()> {
        let path = get_config_path()?;

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let content = serde_json::to_string_pretty(self)?;
        fs::write(&path, content)?;
        Ok(())
    }

    /// Get the persisted acceleration mode override (default: `Auto`).
    pub fn get_acceleration_mode(&self) -> AccelerationMode {
        self.acceleration.unwrap_or_default()
    }

    /// Persist an acceleration mode override (`ForceCpu`, `ForceGpu`, or `Auto`).
    pub fn set_acceleration_mode(&mut self, mode: AccelerationMode) {
        self.acceleration = match mode {
            AccelerationMode::Auto => None,
            other => Some(other),
        };
    }

    /// Clear the persisted acceleration mode override (revert to `Auto`).
    pub fn clear_acceleration_mode(&mut self) {
        self.acceleration = None;
    }

    /// Get the persisted color output choice (default: `Auto`).
    pub fn get_color(&self) -> ColorChoice {
        self.color.unwrap_or_default()
    }

    /// Persist a color output preference.
    pub fn set_color(&mut self, choice: ColorChoice) {
        self.color = match choice {
            ColorChoice::Auto => None,
            other => Some(other),
        };
    }

    /// Clear the persisted color preference (revert to `Auto`).
    pub fn clear_color(&mut self) {
        self.color = None;
    }

    /// Get the default model, if set
    pub fn get_default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    /// Set the default model
    pub fn set_default_model(&mut self, model: impl Into<String>) {
        self.default_model = Some(model.into());
    }

    /// Get the default k (number of results), if set
    pub fn get_default_k(&self) -> Option<usize> {
        self.default_k
    }

    /// Set the default k (number of results)
    pub fn set_default_k(&mut self, k: usize) {
        self.default_k = Some(k);
    }

    /// Clear the default k
    pub fn clear_default_k(&mut self) {
        self.default_k = None;
    }

    /// Get the default n (context lines), if set
    pub fn get_default_n(&self) -> Option<usize> {
        self.default_n
    }

    /// Set the default n (context lines)
    pub fn set_default_n(&mut self, n: usize) {
        self.default_n = Some(n);
    }

    /// Clear the default n
    pub fn clear_default_n(&mut self) {
        self.default_n = None;
    }

    /// Check if FP32 (non-quantized) model should be used
    /// Defaults to true when cuda feature is enabled (better CUDA performance with FP32)
    pub fn use_fp32(&self) -> bool {
        #[cfg(feature = "_cuda")]
        {
            self.fp32.unwrap_or(true)
        }
        #[cfg(not(feature = "_cuda"))]
        {
            self.fp32.unwrap_or(false)
        }
    }

    /// Set whether to use FP32 (non-quantized) model
    pub fn set_fp32(&mut self, fp32: bool) {
        self.fp32 = Some(fp32);
    }

    /// Clear the FP32 setting (revert to default INT8)
    pub fn clear_fp32(&mut self) {
        self.fp32 = None;
    }

    /// Check if document embeddings should be stored as 1-bit signs
    /// (asymmetric binary quantization). Defaults to false (residual codes).
    pub fn use_binary(&self) -> bool {
        self.binary.unwrap_or(false)
    }

    /// Set whether to store document embeddings as 1-bit signs
    pub fn set_binary(&mut self, binary: bool) {
        self.binary = Some(binary);
    }

    /// Clear the binary storage setting (revert to default residual codes)
    pub fn clear_binary(&mut self) {
        self.binary = None;
    }

    /// Get the configured CoreML model cache directory, if any (issue #129).
    pub fn coreml_cache_dir(&self) -> Option<&str> {
        self.coreml_cache_dir.as_deref()
    }

    /// Set a stable CoreML model cache directory (issue #129).
    pub fn set_coreml_cache_dir(&mut self, dir: impl Into<String>) {
        self.coreml_cache_dir = Some(dir.into());
    }

    /// Clear the CoreML model cache directory (revert to default `$TMPDIR`).
    pub fn clear_coreml_cache_dir(&mut self) {
        self.coreml_cache_dir = None;
    }

    /// Get the pool factor for embedding compression
    /// Returns the configured value or the default (2)
    pub fn get_pool_factor(&self) -> usize {
        self.pool_factor.unwrap_or(DEFAULT_POOL_FACTOR)
    }

    /// Set the pool factor for embedding compression
    /// Use 1 to disable pooling, 2+ to enable compression
    pub fn set_pool_factor(&mut self, factor: usize) {
        self.pool_factor = Some(factor.max(1)); // Minimum is 1 (no pooling)
    }

    /// Clear the pool factor setting (revert to default)
    pub fn clear_pool_factor(&mut self) {
        self.pool_factor = None;
    }

    /// Get the user-configured parallel session override, if any
    /// Returns None when config is in auto mode so runtime-aware defaults can be resolved later
    pub fn configured_parallel_sessions(&self) -> Option<usize> {
        self.parallel_sessions.map(|sessions| sessions.max(1))
    }

    /// Get the number of parallel sessions for encoding
    /// Returns the configured value or:
    /// - 1 session when CUDA is enabled AND cuDNN is available (GPUs work best with single session + large batches)
    /// - min(CPU count, 16) otherwise (CPUs benefit from parallel sessions)
    pub fn get_parallel_sessions(&self) -> usize {
        self.configured_parallel_sessions()
            .unwrap_or_else(get_default_parallel_sessions)
    }

    /// Set the number of parallel sessions for encoding
    pub fn set_parallel_sessions(&mut self, sessions: usize) {
        self.parallel_sessions = Some(sessions.max(1)); // Minimum is 1
    }

    /// Clear the parallel sessions setting (revert to default)
    pub fn clear_parallel_sessions(&mut self) {
        self.parallel_sessions = None;
    }

    /// Get the user-configured batch size override, if any
    /// Returns None when config is in auto mode so runtime-aware defaults can be resolved later
    pub fn configured_batch_size(&self) -> Option<usize> {
        self.batch_size.map(|size| size.max(1))
    }

    /// Get the batch size for encoding
    /// Returns the configured value or the runtime default:
    /// - 64 when CUDA is enabled AND cuDNN is available
    /// - 1 otherwise (CPU mode)
    pub fn get_batch_size(&self) -> usize {
        self.configured_batch_size()
            .unwrap_or_else(get_default_batch_size)
    }

    /// Set the batch size for encoding
    pub fn set_batch_size(&mut self, size: usize) {
        self.batch_size = Some(size.max(1)); // Minimum is 1
    }

    /// Clear the batch size setting (revert to default)
    pub fn clear_batch_size(&mut self) {
        self.batch_size = None;
    }

    /// Check if verbose output mode is enabled
    /// Defaults to false (compact output)
    pub fn is_verbose(&self) -> bool {
        self.verbose.unwrap_or(false)
    }

    /// Set verbose output mode
    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = Some(verbose);
    }

    /// Clear the verbose setting (revert to default: false)
    pub fn clear_verbose(&mut self) {
        self.verbose = None;
    }

    /// Check if relative paths should be used in search output
    /// Defaults to true (relative paths)
    pub fn use_relative_paths(&self) -> bool {
        self.relative_paths.unwrap_or(true)
    }

    /// Set relative paths mode
    pub fn set_relative_paths(&mut self, relative: bool) {
        self.relative_paths = Some(relative);
    }

    /// Clear the relative paths setting (revert to default: true)
    pub fn clear_relative_paths(&mut self) {
        self.relative_paths = None;
    }

    /// Get the max parser recursion depth.
    /// Returns configured value or default (1024).
    pub fn get_max_recursion_depth(&self) -> usize {
        self.max_recursion_depth
            .unwrap_or(DEFAULT_MAX_RECURSION_DEPTH)
    }

    /// Set max parser recursion depth (minimum 1).
    pub fn set_max_recursion_depth(&mut self, depth: usize) {
        self.max_recursion_depth = Some(depth.max(1));
    }

    /// Clear max parser recursion depth setting (revert to default).
    pub fn clear_max_recursion_depth(&mut self) {
        self.max_recursion_depth = None;
    }

    /// What the coding-agent hooks advertise. Defaults to [`HookMode::Hybrid`].
    pub fn hook_mode(&self) -> HookMode {
        self.hook_mode.unwrap_or_default()
    }

    /// Set the hook mode
    pub fn set_hook_mode(&mut self, mode: HookMode) {
        self.hook_mode = Some(mode);
    }

    /// Clear the hook mode (revert to default: hybrid)
    pub fn clear_hook_mode(&mut self) {
        self.hook_mode = None;
    }

    /// Check if hybrid search (FTS5 + ColBERT) is enabled.
    /// Defaults to true (enabled).
    pub fn use_hybrid_search(&self) -> bool {
        self.hybrid_search.unwrap_or(true)
    }

    /// Set hybrid search mode
    pub fn set_hybrid_search(&mut self, enabled: bool) {
        self.hybrid_search = Some(enabled);
    }

    /// Clear hybrid search setting (revert to default: true/enabled)
    pub fn clear_hybrid_search(&mut self) {
        self.hybrid_search = None;
    }

    /// Get hybrid search alpha (keyword vs semantic balance).
    ///
    /// Defaults to 0.60. With the dedup + fts5-refetch fixes and the
    /// path-stem / definition / file-coherence / file-collapse stack in
    /// place, the plateau across alpha is broad (0.55–0.70 all land in
    /// the 0.829–0.831 NDCG@10 band on the semble bench) and 0.60 is the
    /// empirical peak.
    ///
    /// Overrideable at runtime via `COLGREP_ALPHA` env var (used by the
    /// benchmark harness to grid-search without rebuilding).
    pub fn get_hybrid_alpha(&self) -> f32 {
        if let Ok(env_alpha) = std::env::var("COLGREP_ALPHA") {
            if let Ok(v) = env_alpha.parse::<f32>() {
                return v.clamp(0.0, 1.0);
            }
        }
        self.hybrid_alpha.unwrap_or(0.60)
    }

    /// Set hybrid search alpha (0.0 = pure keyword, 1.0 = pure semantic).
    pub fn set_hybrid_alpha(&mut self, alpha: f32) {
        self.hybrid_alpha = Some(alpha.clamp(0.0, 1.0));
    }

    /// Clear hybrid alpha setting (revert to default: 0.60).
    pub fn clear_hybrid_alpha(&mut self) {
        self.hybrid_alpha = None;
    }

    /// Get extra ignore patterns
    pub fn get_extra_ignore(&self) -> &[String] {
        &self.extra_ignore
    }

    /// Add a pattern to extra ignore list
    pub fn add_extra_ignore(&mut self, pattern: impl Into<String>) {
        let p = pattern.into();
        if !self.extra_ignore.contains(&p) {
            self.extra_ignore.push(p);
        }
    }

    /// Remove a pattern from extra ignore list. Returns true if found.
    pub fn remove_extra_ignore(&mut self, pattern: &str) -> bool {
        let len = self.extra_ignore.len();
        self.extra_ignore.retain(|p| p != pattern);
        self.extra_ignore.len() < len
    }

    /// Clear all extra ignore patterns
    pub fn clear_extra_ignore(&mut self) {
        self.extra_ignore.clear();
    }

    /// Get force-include patterns
    pub fn get_force_include(&self) -> &[String] {
        &self.force_include
    }

    /// Add a pattern to force-include list
    pub fn add_force_include(&mut self, pattern: impl Into<String>) {
        let p = pattern.into();
        if !self.force_include.contains(&p) {
            self.force_include.push(p);
        }
    }

    /// Remove a pattern from force-include list. Returns true if found.
    pub fn remove_force_include(&mut self, pattern: &str) -> bool {
        let len = self.force_include.len();
        self.force_include.retain(|p| p != pattern);
        self.force_include.len() < len
    }

    /// Clear all force-include patterns
    pub fn clear_force_include(&mut self) {
        self.force_include.clear();
    }

    /// Root-relative force-included directories registered for `project_root`.
    pub fn force_include_dirs_for(&self, project_root: &Path) -> Vec<PathBuf> {
        self.force_include_dirs
            .get(project_root.to_string_lossy().as_ref())
            .map(|subs| subs.iter().map(PathBuf::from).collect())
            .unwrap_or_default()
    }

    /// Register `subdir` (relative to `project_root`) as a force-included
    /// directory. Returns false if an equal or ancestor entry already covers
    /// it; entries the new one subsumes are pruned.
    pub fn add_force_include_dir(&mut self, project_root: &Path, subdir: &Path) -> bool {
        let key = project_root.to_string_lossy().into_owned();
        let entry = self.force_include_dirs.entry(key).or_default();
        if entry.iter().any(|c| subdir.starts_with(Path::new(c))) {
            return false;
        }
        entry.retain(|c| !Path::new(c).starts_with(subdir));
        entry.push(subdir.to_string_lossy().into_owned());
        entry.sort();
        true
    }

    /// Remove the force-included directory registration for `subdir` under
    /// `project_root`. Returns true if an entry was removed.
    pub fn remove_force_include_dir(&mut self, project_root: &Path, subdir: &Path) -> bool {
        let key = project_root.to_string_lossy().into_owned();
        let Some(entry) = self.force_include_dirs.get_mut(&key) else {
            return false;
        };
        let len = entry.len();
        entry.retain(|c| Path::new(c) != subdir);
        let removed = entry.len() < len;
        if entry.is_empty() {
            self.force_include_dirs.remove(&key);
        }
        removed
    }

    /// Clear all force-included directory registrations, across all projects.
    pub fn clear_force_include_dirs(&mut self) {
        self.force_include_dirs.clear();
    }
}

/// Base config directory, honoring `XDG_CONFIG_HOME` on all platforms (including
/// macOS, where `dirs::config_dir()` ignores it by design).
/// Falls back to `dirs::config_dir()` (platform default) when unset or empty.
pub fn xdg_config_home_or_default() -> Result<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Ok(PathBuf::from(xdg));
        }
    }
    dirs::config_dir().context("Could not determine config directory")
}

/// Get the path to the config file (`$XDG_CONFIG_HOME/colgrep/config.json`, or platform default).
pub fn get_config_path() -> Result<PathBuf> {
    Ok(xdg_config_home_or_default()?
        .join("colgrep")
        .join(CONFIG_FILE))
}

/// Legacy config path under the data directory (`~/.local/share/colgrep/config.json`),
/// checked as a read fallback so existing installs keep their settings transparently.
pub fn get_legacy_config_path() -> Result<PathBuf> {
    let data_dir = get_colgrep_data_dir()?;
    let parent = data_dir
        .parent()
        .context("Could not determine legacy config directory")?;
    Ok(parent.join(CONFIG_FILE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = Config::default();
        assert!(config.default_model.is_none());
        assert!(config.get_default_model().is_none());
        assert!(config.default_k.is_none());
        assert!(config.get_default_k().is_none());
        assert!(config.default_n.is_none());
        assert!(config.get_default_n().is_none());
    }

    #[test]
    fn test_config_set_default_model() {
        let mut config = Config::default();
        config.set_default_model("test-model");
        assert_eq!(config.get_default_model(), Some("test-model"));
    }

    #[test]
    fn test_config_set_default_model_string() {
        let mut config = Config::default();
        config.set_default_model(String::from("another-model"));
        assert_eq!(config.get_default_model(), Some("another-model"));
    }

    #[test]
    fn test_config_serialization() {
        let mut config = Config::default();
        config.set_default_model("lightonai/LateOn-Code-edge");

        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("lightonai/LateOn-Code-edge"));

        let deserialized: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(
            deserialized.get_default_model(),
            Some("lightonai/LateOn-Code-edge")
        );
    }

    #[test]
    fn test_config_serialization_empty() {
        let config = Config::default();
        let json = serde_json::to_string(&config).unwrap();
        // Should not contain default_model key when None (skip_serializing_if)
        assert!(!json.contains("default_model"));

        let deserialized: Config = serde_json::from_str(&json).unwrap();
        assert!(deserialized.get_default_model().is_none());
    }

    #[test]
    fn test_config_deserialization_missing_field() {
        // Config should deserialize even if default_model is missing
        let json = "{}";
        let config: Config = serde_json::from_str(json).unwrap();
        assert!(config.get_default_model().is_none());
    }

    #[test]
    fn test_config_deserialization_null_field() {
        // Config should handle explicit null
        let json = r#"{"default_model": null}"#;
        let config: Config = serde_json::from_str(json).unwrap();
        assert!(config.get_default_model().is_none());
    }

    #[test]
    fn test_config_path_exists() {
        // Just verify the function doesn't panic
        let result = get_config_path();
        assert!(result.is_ok());
        let path = result.unwrap();
        assert!(path.to_string_lossy().contains("config.json"));
    }

    #[test]
    fn test_config_default_k() {
        let config = Config::default();
        assert!(config.get_default_k().is_none());
    }

    #[test]
    fn test_config_set_default_k() {
        let mut config = Config::default();
        config.set_default_k(25);
        assert_eq!(config.get_default_k(), Some(25));
    }

    #[test]
    fn test_config_clear_default_k() {
        let mut config = Config::default();
        config.set_default_k(25);
        assert_eq!(config.get_default_k(), Some(25));
        config.clear_default_k();
        assert!(config.get_default_k().is_none());
    }

    #[test]
    fn test_config_default_n() {
        let config = Config::default();
        assert!(config.get_default_n().is_none());
    }

    #[test]
    fn test_config_set_default_n() {
        let mut config = Config::default();
        config.set_default_n(10);
        assert_eq!(config.get_default_n(), Some(10));
    }

    #[test]
    fn test_config_clear_default_n() {
        let mut config = Config::default();
        config.set_default_n(10);
        assert_eq!(config.get_default_n(), Some(10));
        config.clear_default_n();
        assert!(config.get_default_n().is_none());
    }

    #[test]
    fn test_config_serialization_with_k_and_n() {
        let mut config = Config::default();
        config.set_default_k(20);
        config.set_default_n(8);

        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("\"default_k\":20"));
        assert!(json.contains("\"default_n\":8"));

        let deserialized: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.get_default_k(), Some(20));
        assert_eq!(deserialized.get_default_n(), Some(8));
    }

    #[test]
    fn test_config_serialization_skips_none_k_n() {
        let config = Config::default();
        let json = serde_json::to_string(&config).unwrap();
        assert!(!json.contains("default_k"));
        assert!(!json.contains("default_n"));
    }

    #[test]
    fn test_config_deserialization_with_k_n() {
        let json = r#"{"default_k": 30, "default_n": 12}"#;
        let config: Config = serde_json::from_str(json).unwrap();
        assert_eq!(config.get_default_k(), Some(30));
        assert_eq!(config.get_default_n(), Some(12));
    }

    #[test]
    fn test_default_parallel_sessions_capped_at_16() {
        // Verify the constant is set to 16
        assert_eq!(MAX_PARALLEL_SESSIONS_CPU, 16);

        let sessions = get_default_parallel_sessions();
        #[cfg(feature = "_cuda")]
        let expected = match env_acceleration_mode_lossy() {
            AccelerationMode::ForceCpu => std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(16)
                .min(MAX_PARALLEL_SESSIONS_CPU),
            AccelerationMode::ForceGpu => DEFAULT_PARALLEL_SESSIONS_GPU,
            AccelerationMode::Auto => {
                if crate::onnx_runtime::is_cudnn_available() {
                    DEFAULT_PARALLEL_SESSIONS_GPU
                } else {
                    std::thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(16)
                        .min(MAX_PARALLEL_SESSIONS_CPU)
                }
            }
        };
        #[cfg(not(feature = "_cuda"))]
        let expected = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(16)
            .min(MAX_PARALLEL_SESSIONS_CPU);

        assert_eq!(sessions, expected);
        assert!(
            sessions <= MAX_PARALLEL_SESSIONS_CPU || sessions == DEFAULT_PARALLEL_SESSIONS_GPU,
            "Sessions should match either the capped CPU default or the fixed GPU default"
        );
    }

    #[test]
    fn test_config_parallel_sessions_default() {
        let config = Config::default();
        let sessions = config.get_parallel_sessions();
        // Should be min(cpu_count, 16)
        assert!(sessions >= 1);
        assert!(sessions <= 16);
    }

    #[test]
    fn test_config_auto_getters_resolve_to_concrete_values() {
        let config = Config::default();

        assert!(config.parallel_sessions.is_none());
        assert!(config.batch_size.is_none());
        assert!(config.configured_parallel_sessions().is_none());
        assert!(config.configured_batch_size().is_none());
        assert!(config.get_parallel_sessions() >= 1);
        assert!(config.get_batch_size() >= 1);
    }

    #[test]
    fn test_config_configured_runtime_overrides_normalize_legacy_zero_values() {
        let config = Config {
            parallel_sessions: Some(0),
            batch_size: Some(0),
            ..Default::default()
        };

        assert_eq!(config.configured_parallel_sessions(), Some(1));
        assert_eq!(config.configured_batch_size(), Some(1));
        assert_eq!(config.get_parallel_sessions(), 1);
        assert_eq!(config.get_batch_size(), 1);
    }

    #[test]
    fn test_extra_ignore_default_empty() {
        let config = Config::default();
        assert!(config.get_extra_ignore().is_empty());
    }

    #[test]
    fn test_add_extra_ignore() {
        let mut config = Config::default();
        config.add_extra_ignore("generated");
        config.add_extra_ignore("*.pb.go");
        assert_eq!(config.get_extra_ignore(), &["generated", "*.pb.go"]);
    }

    #[test]
    fn test_add_extra_ignore_dedup() {
        let mut config = Config::default();
        config.add_extra_ignore("generated");
        config.add_extra_ignore("generated");
        assert_eq!(config.get_extra_ignore(), &["generated"]);
    }

    #[test]
    fn test_remove_extra_ignore() {
        let mut config = Config::default();
        config.add_extra_ignore("generated");
        config.add_extra_ignore("migrations");
        assert!(config.remove_extra_ignore("generated"));
        assert_eq!(config.get_extra_ignore(), &["migrations"]);
        assert!(!config.remove_extra_ignore("nonexistent"));
    }

    #[test]
    fn test_clear_extra_ignore() {
        let mut config = Config::default();
        config.add_extra_ignore("a");
        config.add_extra_ignore("b");
        config.clear_extra_ignore();
        assert!(config.get_extra_ignore().is_empty());
    }

    #[test]
    fn test_force_include_default_empty() {
        let config = Config::default();
        assert!(config.get_force_include().is_empty());
    }

    #[test]
    fn test_add_force_include() {
        let mut config = Config::default();
        config.add_force_include(".vscode");
        config.add_force_include("vendor/internal");
        assert_eq!(config.get_force_include(), &[".vscode", "vendor/internal"]);
    }

    #[test]
    fn test_add_force_include_dedup() {
        let mut config = Config::default();
        config.add_force_include(".vscode");
        config.add_force_include(".vscode");
        assert_eq!(config.get_force_include(), &[".vscode"]);
    }

    #[test]
    fn test_remove_force_include() {
        let mut config = Config::default();
        config.add_force_include(".vscode");
        config.add_force_include("build");
        assert!(config.remove_force_include(".vscode"));
        assert_eq!(config.get_force_include(), &["build"]);
        assert!(!config.remove_force_include("nonexistent"));
    }

    #[test]
    fn test_clear_force_include() {
        let mut config = Config::default();
        config.add_force_include("a");
        config.add_force_include("b");
        config.clear_force_include();
        assert!(config.get_force_include().is_empty());
    }

    #[test]
    fn test_ignore_force_include_serialization() {
        let mut config = Config::default();
        config.add_extra_ignore("generated");
        config.add_extra_ignore("*.pb.go");
        config.add_force_include(".vscode");

        let json = serde_json::to_string_pretty(&config).unwrap();
        assert!(json.contains("extra_ignore"));
        assert!(json.contains("generated"));
        assert!(json.contains("force_include"));
        assert!(json.contains(".vscode"));

        let deserialized: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.get_extra_ignore(), &["generated", "*.pb.go"]);
        assert_eq!(deserialized.get_force_include(), &[".vscode"]);
    }

    #[test]
    fn test_ignore_force_include_serialization_skips_empty() {
        let config = Config::default();
        let json = serde_json::to_string(&config).unwrap();
        assert!(!json.contains("extra_ignore"));
        assert!(!json.contains("force_include"));
    }

    #[test]
    fn test_ignore_force_include_deserialization_missing() {
        // Old config files without these fields should work fine
        let json = r#"{"default_k": 10}"#;
        let config: Config = serde_json::from_str(json).unwrap();
        assert!(config.get_extra_ignore().is_empty());
        assert!(config.get_force_include().is_empty());
    }

    #[test]
    fn test_relative_paths_default_true() {
        let config = Config::default();
        assert!(config.use_relative_paths());
    }

    #[test]
    fn test_relative_paths_set_clear() {
        let mut config = Config::default();
        config.set_relative_paths(false);
        assert!(!config.use_relative_paths());

        config.clear_relative_paths();
        assert!(config.use_relative_paths());
    }

    #[test]
    fn test_relative_paths_serialization() {
        let mut config = Config::default();
        // Not set — should be omitted
        let json = serde_json::to_string(&config).unwrap();
        assert!(!json.contains("relative_paths"));

        // Set — should appear
        config.set_relative_paths(true);
        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("relative_paths"));

        let deserialized: Config = serde_json::from_str(&json).unwrap();
        assert!(deserialized.use_relative_paths());
    }

    #[test]
    fn test_set_fp32_forces_fp32_regression_130() {
        // Regression for #130: `settings --fp32` must persist a value that makes
        // use_fp32() resolve to true on every build. Clearing the field instead
        // resolves to INT8 on non-CUDA builds, which is the bug.
        let mut config = Config::default();

        config.set_fp32(true);
        assert_eq!(config.fp32, Some(true));
        assert!(
            config.use_fp32(),
            "set_fp32(true) must force FP32 regardless of build features"
        );

        config.set_fp32(false);
        assert_eq!(config.fp32, Some(false));
        assert!(!config.use_fp32());

        // `--default-precision` clears the override, reverting to the build default.
        config.clear_fp32();
        assert_eq!(config.fp32, None);
    }

    #[test]
    fn test_fp32_override_survives_serialization() {
        let mut config = Config::default();
        config.set_fp32(true);
        let json = serde_json::to_string(&config).unwrap();
        let restored: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.fp32, Some(true));
        assert!(restored.use_fp32());
    }

    #[test]
    fn test_binary_defaults_off() {
        let config = Config::default();
        assert_eq!(config.binary, None);
        assert!(!config.use_binary());
        // Absent from JSON when unset (no behavior change for existing configs).
        assert!(!serde_json::to_string(&config).unwrap().contains("binary"));
    }

    #[test]
    fn test_binary_set_clear() {
        let mut config = Config::default();
        config.set_binary(true);
        assert_eq!(config.binary, Some(true));
        assert!(config.use_binary());

        config.set_binary(false);
        assert!(!config.use_binary());

        config.clear_binary();
        assert_eq!(config.binary, None);
        assert!(!config.use_binary());
    }

    #[test]
    fn test_binary_survives_serialization() {
        let mut config = Config::default();
        config.set_binary(true);
        let json = serde_json::to_string(&config).unwrap();
        let restored: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.binary, Some(true));
        assert!(restored.use_binary());
    }

    #[test]
    fn test_coreml_cache_dir_default_none() {
        // Default: unset → uses the default per-user cache dir (issue #129).
        let config = Config::default();
        assert!(config.coreml_cache_dir().is_none());
    }

    #[test]
    fn test_coreml_cache_dir_set_clear() {
        let mut config = Config::default();
        config.set_coreml_cache_dir("/private/tmp/colgrep-coreml");
        assert_eq!(
            config.coreml_cache_dir(),
            Some("/private/tmp/colgrep-coreml")
        );
        config.clear_coreml_cache_dir();
        assert!(config.coreml_cache_dir().is_none());
    }

    #[test]
    fn test_coreml_cache_dir_serialization() {
        // Persists across runs; absent from JSON when unset (no behavior change).
        let mut config = Config::default();
        assert!(!serde_json::to_string(&config)
            .unwrap()
            .contains("coreml_cache_dir"));

        config.set_coreml_cache_dir("/private/tmp/colgrep-coreml");
        let json = serde_json::to_string(&config).unwrap();
        let restored: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.coreml_cache_dir(),
            Some("/private/tmp/colgrep-coreml")
        );
    }

    #[test]
    fn test_add_force_include_dir() {
        let mut config = Config::default();
        let root = Path::new("/project");

        assert!(config.add_force_include_dir(root, Path::new("corpus")));
        assert_eq!(
            config.force_include_dirs_for(root),
            vec![PathBuf::from("corpus")]
        );
        // Other projects are unaffected.
        assert!(config
            .force_include_dirs_for(Path::new("/other"))
            .is_empty());
    }

    #[test]
    fn test_add_force_include_dir_already_covered() {
        let mut config = Config::default();
        let root = Path::new("/project");
        config.add_force_include_dir(root, Path::new("corpus"));

        // An exact duplicate or a descendant of an existing entry adds nothing.
        assert!(!config.add_force_include_dir(root, Path::new("corpus")));
        assert!(!config.add_force_include_dir(root, Path::new("corpus/nested")));
        assert_eq!(
            config.force_include_dirs_for(root),
            vec![PathBuf::from("corpus")]
        );
    }

    #[test]
    fn test_add_force_include_dir_prunes_subsumed_entries() {
        let mut config = Config::default();
        let root = Path::new("/project");
        config.add_force_include_dir(root, Path::new("artifacts/traces"));

        // Covering the ancestor subsumes the finer-grained entry.
        assert!(config.add_force_include_dir(root, Path::new("artifacts")));
        assert_eq!(
            config.force_include_dirs_for(root),
            vec![PathBuf::from("artifacts")]
        );
    }

    #[test]
    fn test_add_force_include_dir_component_boundary() {
        let mut config = Config::default();
        let root = Path::new("/project");
        config.add_force_include_dir(root, Path::new("corpus"));

        // `corpus-extra` shares a string prefix with `corpus` but is a distinct
        // directory: it is neither covered by nor subsumed into that entry.
        assert!(config.add_force_include_dir(root, Path::new("corpus-extra")));
        assert_eq!(
            config.force_include_dirs_for(root),
            vec![PathBuf::from("corpus"), PathBuf::from("corpus-extra")]
        );
    }

    #[test]
    fn test_remove_force_include_dir() {
        let mut config = Config::default();
        let root = Path::new("/project");
        config.add_force_include_dir(root, Path::new("corpus"));

        assert!(config.remove_force_include_dir(root, Path::new("corpus")));
        assert!(config.force_include_dirs_for(root).is_empty());
        // The now-empty project key is dropped from the map entirely.
        assert!(config.force_include_dirs.is_empty());
        assert!(!config.remove_force_include_dir(root, Path::new("corpus")));
    }

    #[test]
    fn test_force_include_dirs_serialization_roundtrip() {
        let mut config = Config::default();
        // Absent from JSON when empty, so existing configs stay untouched.
        assert!(!serde_json::to_string(&config)
            .unwrap()
            .contains("force_include_dirs"));

        config.add_force_include_dir(Path::new("/project"), Path::new("corpus"));
        let json = serde_json::to_string(&config).unwrap();
        let restored: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.force_include_dirs_for(Path::new("/project")),
            vec![PathBuf::from("corpus")]
        );
    }

    #[test]
    fn test_config_acceleration_and_color_roundtrip() {
        let mut config = Config::default();
        assert_eq!(config.get_acceleration_mode(), AccelerationMode::Auto);
        assert_eq!(config.get_color(), ColorChoice::Auto);

        config.set_acceleration_mode(AccelerationMode::ForceGpu);
        config.set_color(ColorChoice::Never);
        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("\"force-gpu\""));
        assert!(json.contains("\"never\""));

        let restored: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.get_acceleration_mode(), AccelerationMode::ForceGpu);
        assert_eq!(restored.get_color(), ColorChoice::Never);

        config.set_acceleration_mode(AccelerationMode::Auto);
        config.set_color(ColorChoice::Auto);
        let json_auto = serde_json::to_string(&config).unwrap();
        assert!(!json_auto.contains("acceleration"));
        assert!(!json_auto.contains("color"));
    }

    #[test]
    fn test_config_xdg_path_and_legacy_fallback() {
        use std::sync::{Mutex, OnceLock};
        static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();

        let prev_cfg = std::env::var_os("XDG_CONFIG_HOME");
        let prev_data = std::env::var_os("XDG_DATA_HOME");
        let prev_colgrep_data = std::env::var_os("COLGREP_DATA_DIR");

        let tmp = tempfile::tempdir().unwrap();
        let xdg_cfg = tmp.path().join("cfg");
        let xdg_data = tmp.path().join("data");
        std::env::set_var("XDG_CONFIG_HOME", &xdg_cfg);
        std::env::set_var("XDG_DATA_HOME", &xdg_data);
        std::env::remove_var("COLGREP_DATA_DIR");

        // Primary path uses XDG_CONFIG_HOME
        let cfg_path = get_config_path().unwrap();
        assert_eq!(cfg_path, xdg_cfg.join("colgrep").join("config.json"));

        // Legacy fallback loads from XDG_DATA_HOME/colgrep/config.json when new path doesn't exist
        let legacy_path = get_legacy_config_path().unwrap();
        assert_eq!(legacy_path, xdg_data.join("colgrep").join("config.json"));
        fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        fs::write(
            &legacy_path,
            r#"{"default_k": 33, "relative_paths": false}"#,
        )
        .unwrap();

        let loaded = Config::load().unwrap();
        assert_eq!(loaded.get_default_k(), Some(33));
        assert!(!loaded.use_relative_paths());

        // Saving writes to the XDG config path, which then takes precedence over legacy
        let mut updated = loaded;
        updated.set_default_k(77);
        updated.save().unwrap();
        assert!(cfg_path.exists());
        let reloaded = Config::load().unwrap();
        assert_eq!(reloaded.get_default_k(), Some(77));

        // Restore env
        match prev_cfg {
            Some(v) => std::env::set_var("XDG_CONFIG_HOME", v),
            None => std::env::remove_var("XDG_CONFIG_HOME"),
        }
        match prev_data {
            Some(v) => std::env::set_var("XDG_DATA_HOME", v),
            None => std::env::remove_var("XDG_DATA_HOME"),
        }
        match prev_colgrep_data {
            Some(v) => std::env::set_var("COLGREP_DATA_DIR", v),
            None => std::env::remove_var("COLGREP_DATA_DIR"),
        }
    }
}
