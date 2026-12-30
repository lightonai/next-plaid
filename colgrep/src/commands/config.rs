use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::cli::AgentSettingsArgs;
use colgrep::{
    acceleration::AccelerationMode, color::ColorChoice, ensure_model, ensure_onnx_runtime, Config,
    DEFAULT_MAX_RECURSION_DEPTH, DEFAULT_MODEL, DEFAULT_POOL_FACTOR,
};

fn format_parallel_setting(config: &Config) -> String {
    config
        .configured_parallel_sessions()
        .map(|sessions| sessions.to_string())
        .unwrap_or_else(|| "auto (runtime-resolved)".to_string())
}

fn format_batch_size_setting(config: &Config) -> String {
    config
        .configured_batch_size()
        .map(|batch_size| batch_size.to_string())
        .unwrap_or_else(|| "auto (runtime-resolved)".to_string())
}

pub fn cmd_set_model(model: &str) -> Result<()> {
    use next_plaid_onnx::Colbert;

    // Load current config
    let mut config = Config::load()?;
    let current_model = config.get_default_model().map(|s| s.to_string());

    // Check if model is changing
    let is_changing = current_model.as_deref() != Some(model);

    if !is_changing {
        println!("✅ Default model already set to: {}", model);
        return Ok(());
    }

    // Validate the new model before switching
    eprintln!("🔍 Validating model: {}", model);

    // Try to download/locate the model (quiet since we already printed "Validating model")
    let model_path = match ensure_model(Some(model), true) {
        Ok(path) => path,
        Err(e) => {
            eprintln!("❌ Failed to download model: {}", e);
            if let Some(ref current) = current_model {
                eprintln!("   Keeping current model: {}", current);
            }
            return Err(e);
        }
    };

    // Ensure ONNX Runtime is available before loading the model
    ensure_onnx_runtime()?;

    // Try to load the model to verify it's compatible
    // Suppress stderr during model loading to hide CoreML's harmless
    // "Context leak detected" warnings on macOS
    let build_result = colgrep::stderr::with_suppressed_stderr(|| {
        Colbert::builder(&model_path)
            .with_quantized(colgrep::resolve_quantized(&model_path, true))
            .build()
    });
    match build_result {
        Ok(_) => {
            eprintln!("✅ Model validated successfully");
        }
        Err(e) => {
            eprintln!("❌ Model is not compatible: {}", e);
            if let Some(ref current) = current_model {
                eprintln!("   Keeping current model: {}", current);
            }
            anyhow::bail!("Model validation failed: {}", e);
        }
    }

    // Indexes are now scoped per (project, model), so switching models does not
    // corrupt existing indexes. We keep them intact: the new model will reuse
    // its own index if one exists, or build one on the next run. Previously
    // built indexes for other models remain searchable if the user switches back.
    if current_model.is_some() {
        eprintln!(
            "🔄 Switching model from {} to {}",
            current_model.as_deref().unwrap_or(DEFAULT_MODEL),
            model
        );
        eprintln!("   Existing indexes for other models are kept (each model has its own index).");
    }

    // Save new model preference
    config.set_default_model(model);
    config.save()?;

    println!("✅ Default model set to: {}", model);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_config(
    default_k: Option<usize>,
    default_n: Option<usize>,
    fp32: bool,
    int8: bool,
    default_precision: bool,
    force_cpu: bool,
    force_gpu: bool,
    default_acceleration: bool,
    color: Option<ColorChoice>,
    coreml_cache_dir: Option<String>,
    clear_coreml_cache_dir: bool,
    pool_factor: Option<usize>,
    parallel_sessions: Option<usize>,
    batch_size: Option<usize>,
    max_recursion_depth: Option<usize>,
    verbose: bool,
    no_verbose: bool,
    relative_paths: bool,
    no_relative_paths: bool,
    hybrid_search: bool,
    no_hybrid_search: bool,
    hook_mode: Option<String>,
    alpha: Option<f32>,
    binary: bool,
    no_binary: bool,
    add_ignore: Vec<String>,
    remove_ignore: Vec<String>,
    add_force_include: Vec<String>,
    remove_force_include: Vec<String>,
    clear_ignore: bool,
    clear_force_include: bool,
    agent: AgentSettingsArgs,
) -> Result<()> {
    let mut config = Config::load()?;

    if !agent.is_empty() {
        super::agent::apply_agent_settings(&mut config.agent, &agent)?;
        config.save()?;
        println!("✅ Agent settings updated");
        println!();
        super::agent::print_agent_settings(&config.agent);
    }

    let has_ignore_changes = !add_ignore.is_empty()
        || !remove_ignore.is_empty()
        || !add_force_include.is_empty()
        || !remove_force_include.is_empty()
        || clear_ignore
        || clear_force_include;

    // If no options provided, show current config
    if default_k.is_none()
        && default_n.is_none()
        && !fp32
        && !int8
        && !default_precision
        && !force_cpu
        && !force_gpu
        && !default_acceleration
        && color.is_none()
        && coreml_cache_dir.is_none()
        && !clear_coreml_cache_dir
        && pool_factor.is_none()
        && parallel_sessions.is_none()
        && batch_size.is_none()
        && max_recursion_depth.is_none()
        && !verbose
        && !no_verbose
        && !relative_paths
        && !no_relative_paths
        && !hybrid_search
        && !no_hybrid_search
        && hook_mode.is_none()
        && alpha.is_none()
        && !binary
        && !no_binary
        && !has_ignore_changes
    {
        if !agent.is_empty() {
            return Ok(());
        }
        println!("Current configuration:");
        println!();

        // Model
        match config.get_default_model() {
            Some(model) => println!("  model:       {}", model),
            None => println!("  model:       {} (default)", DEFAULT_MODEL),
        }

        // Precision
        let precision = if config.use_fp32() { "fp32" } else { "int8" };
        if config.fp32.is_some() {
            println!("  precision:   {}", precision);
        } else {
            println!("  precision:   {} (build default)", precision);
        }

        // Acceleration mode
        match config.acceleration {
            Some(mode) => println!("  accel:       {}", mode.as_str()),
            None => println!("  accel:       auto (default)"),
        }

        // Color
        match config.color {
            Some(choice) => println!("  color:       {}", choice.as_str()),
            None => println!("  color:       auto (default)"),
        }

        // CoreML model cache directory (issue #129)
        match config.coreml_cache_dir() {
            Some(dir) => println!("  coreml-cache: {}", dir),
            None => println!("  coreml-cache: (default: ~/Library/Caches/next-plaid/coreml)"),
        }

        // Pool factor
        let pf = config.get_pool_factor();
        if config.pool_factor.is_some() {
            if pf == 1 {
                println!("  pool-factor: {} (pooling disabled)", pf);
            } else {
                println!("  pool-factor: {}", pf);
            }
        } else {
            println!("  pool-factor: {} (default)", DEFAULT_POOL_FACTOR);
        }

        println!("  parallel:    {}", format_parallel_setting(&config));

        println!("  batch-size:  {}", format_batch_size_setting(&config));

        // k
        match config.get_default_k() {
            Some(k) => println!("  k:           {}", k),
            None => println!("  k:           25 (default)"),
        }

        // n
        match config.get_default_n() {
            Some(n) => println!("  n:           {}", n),
            None => println!("  n:           6 (default)"),
        }

        // verbose
        if config.is_verbose() {
            println!("  verbose:     true");
        } else {
            println!("  verbose:     false (default)");
        }

        // relative paths
        if config.use_relative_paths() {
            if config.relative_paths.is_some() {
                println!("  rel-paths:   true");
            } else {
                println!("  rel-paths:   true (default)");
            }
        } else {
            println!("  rel-paths:   false");
        }

        // hybrid search
        if config.use_hybrid_search() {
            if config.hybrid_search.is_some() {
                println!("  hybrid:      true");
            } else {
                println!("  hybrid:      true (default)");
            }
        } else {
            println!("  hybrid:      false");
        }

        // hook mode
        if config.hook_mode.is_some() {
            println!("  hook-mode:   {}", config.hook_mode().as_str());
        } else {
            println!("  hook-mode:   {} (default)", config.hook_mode().as_str());
        }

        // hybrid alpha
        let ha = config.get_hybrid_alpha();
        if config.hybrid_alpha.is_some() {
            println!("  alpha:       {:.2}", ha);
        } else {
            println!("  alpha:       {:.2} (default)", ha);
        }

        // binary embedding storage
        if config.use_binary() {
            println!("  binary:      true (1-bit embeddings)");
        } else {
            println!("  binary:      false (default)");
        }

        // max recursion depth
        let max_depth = config.get_max_recursion_depth();
        if config.max_recursion_depth.is_some() {
            println!("  max-depth:   {}", max_depth);
        } else {
            println!("  max-depth:   {} (default)", DEFAULT_MAX_RECURSION_DEPTH);
        }

        // Extra ignore patterns
        let extra = config.get_extra_ignore();
        if extra.is_empty() {
            println!("  ignore:      (none, using defaults only)");
        } else {
            println!("  ignore:      {}", extra.join(", "));
        }

        // Force-include patterns
        let fi = config.get_force_include();
        if fi.is_empty() && config.force_include_dirs.is_empty() {
            println!("  force-incl:  (none)");
        } else {
            if !fi.is_empty() {
                println!("  force-incl:  {}", fi.join(", "));
            }
            // Per-project directory registrations (`colgrep init` on an
            // excluded dir, or `--force-include <dir>`)
            for (root, subs) in &config.force_include_dirs {
                for sub in subs {
                    println!("  force-incl:  {}", Path::new(root).join(sub).display());
                }
            }
        }

        println!();
        super::agent::print_agent_settings(&config.agent);

        println!();
        println!("Use --k or --n to set values. Use 0 to reset to default.");
        println!("Use --fp32 or --int8 to change model precision.");
        println!(
            "Use --force-gpu, --force-cpu, or --default-acceleration to configure GPU/CPU mode."
        );
        println!("Use --color <auto|always|never> to set default color output.");
        println!("Use --pool-factor to set embedding compression (1=disabled, 2+=enabled). Use 0 to reset.");
        println!("Use --parallel to set number of parallel ONNX sessions. Use 0 to reset to auto (CPU count).");
        println!("Use --batch-size to set batch size per session. Use 0 to reset to default (1).");
        println!(
            "Use --max-recursion-depth to set parser recursion guard. Use 0 to reset to default."
        );
        println!("Use --verbose or --no-verbose to set default output mode.");
        println!("Use --relative-paths or --no-relative-paths to toggle relative/absolute paths.");
        println!("Use --hybrid-search or --no-hybrid-search to toggle FTS5 hybrid search.");
        println!(
            "Use --alpha to set hybrid search balance (0=keyword, 1=semantic). Use 0 to reset."
        );
        println!("Use --ignore/--no-ignore to add/remove extra ignore patterns. --clear-ignore to reset.");
        println!("Use --force-include/--no-force-include to add/remove force-includes: an existing directory registers per-project (overrides .gitignore), anything else is a global pattern. --clear-force-include to reset.");
        return Ok(());
    }

    let mut changed = false;

    // Set or clear k
    if let Some(k) = default_k {
        if k == 0 {
            config.clear_default_k();
            println!("✅ Reset default k to 25 (default)");
        } else {
            config.set_default_k(k);
            println!("✅ Set default k to {}", k);
        }
        changed = true;
    }

    // Set or clear n
    if let Some(n) = default_n {
        if n == 0 {
            config.clear_default_n();
            println!("✅ Reset default n to 6 (default)");
        } else {
            config.set_default_n(n);
            println!("✅ Set default n to {}", n);
        }
        changed = true;
    }

    // Set fp32 or int8 (or reset to the build default)
    if fp32 {
        // Persist an explicit override. Clearing would not force FP32 on non-CUDA
        // builds, where a missing value resolves to INT8 (issue #130).
        config.set_fp32(true);
        println!("✅ Set model precision to FP32 (full-precision)");
        changed = true;
    } else if int8 {
        config.set_fp32(false);
        println!("✅ Set model precision to INT8 (quantized)");
        changed = true;
    } else if default_precision {
        config.clear_fp32();
        println!("✅ Reset model precision to build default (FP32 on CUDA, INT8 otherwise)");
        changed = true;
    }

    // Set acceleration mode (force-gpu / force-cpu / auto)
    if force_gpu {
        config.set_acceleration_mode(AccelerationMode::ForceGpu);
        println!("✅ Set acceleration mode to force-gpu");
        changed = true;
    } else if force_cpu {
        config.set_acceleration_mode(AccelerationMode::ForceCpu);
        println!("✅ Set acceleration mode to force-cpu");
        changed = true;
    } else if default_acceleration {
        config.clear_acceleration_mode();
        println!("✅ Reset acceleration mode to auto (default)");
        changed = true;
    }

    // Set color output preference
    if let Some(choice) = color {
        if choice == ColorChoice::Auto {
            config.clear_color();
            println!("✅ Reset color output to auto (default)");
        } else {
            config.set_color(choice);
            println!("✅ Set color output to {}", choice.as_str());
        }
        changed = true;
    }

    // Set or clear the CoreML model cache directory (issue #129)
    if let Some(dir) = coreml_cache_dir {
        config.set_coreml_cache_dir(&dir);
        println!("✅ Set CoreML model cache directory to: {}", dir);
        println!("   CoreML will compile and cache models here.");
        changed = true;
    } else if clear_coreml_cache_dir {
        config.clear_coreml_cache_dir();
        println!(
            "✅ Cleared CoreML model cache directory (using default ~/Library/Caches/next-plaid/coreml)"
        );
        changed = true;
    }

    // Set or clear pool factor
    if let Some(pf) = pool_factor {
        if pf == 0 {
            config.clear_pool_factor();
            println!("✅ Reset pool factor to {} (default)", DEFAULT_POOL_FACTOR);
        } else {
            config.set_pool_factor(pf);
            if pf == 1 {
                println!("✅ Set pool factor to {} (pooling disabled)", pf);
            } else {
                println!("✅ Set pool factor to {}", pf);
            }
        }
        changed = true;
    }

    // Set or clear parallel sessions
    if let Some(ps) = parallel_sessions {
        if ps == 0 {
            config.clear_parallel_sessions();
            println!("✅ Reset parallel sessions to auto (runtime-resolved)");
        } else {
            config.set_parallel_sessions(ps);
            println!("✅ Set parallel sessions to {}", ps);
        }
        changed = true;
    }

    // Set or clear batch size
    if let Some(bs) = batch_size {
        if bs == 0 {
            config.clear_batch_size();
            println!("✅ Reset batch size to auto (runtime-resolved)");
        } else {
            config.set_batch_size(bs);
            println!("✅ Set batch size to {}", bs);
        }
        changed = true;
    }

    // Set or clear max recursion depth
    if let Some(depth) = max_recursion_depth {
        if depth == 0 {
            config.clear_max_recursion_depth();
            println!(
                "✅ Reset max recursion depth to {} (default)",
                DEFAULT_MAX_RECURSION_DEPTH
            );
        } else {
            config.set_max_recursion_depth(depth);
            println!("✅ Set max recursion depth to {}", depth);
        }
        changed = true;
    }

    // Set verbose or no_verbose
    if verbose {
        config.set_verbose(true);
        println!("✅ Enabled verbose output by default");
        changed = true;
    } else if no_verbose {
        config.clear_verbose();
        println!("✅ Disabled verbose output (compact mode is now default)");
        changed = true;
    }

    // Set relative paths or no_relative_paths
    if relative_paths {
        config.set_relative_paths(true);
        println!("✅ Enabled relative paths in search output");
        changed = true;
    } else if no_relative_paths {
        config.set_relative_paths(false);
        println!("✅ Disabled relative paths (absolute paths are now default)");
        changed = true;
    }

    // Set hybrid search or no_hybrid_search
    if hybrid_search {
        config.clear_hybrid_search();
        println!("✅ Enabled hybrid search (FTS5 keyword + ColBERT semantic)");
        changed = true;
    } else if no_hybrid_search {
        config.set_hybrid_search(false);
        println!("✅ Disabled hybrid search (pure semantic search mode)");
        changed = true;
    }

    // Set or clear the hook mode
    if let Some(mode) = hook_mode.as_deref() {
        if mode == "default" {
            config.clear_hook_mode();
        } else {
            config.set_hook_mode(mode.parse().map_err(|e: String| anyhow::anyhow!(e))?);
        }
        let what = match config.hook_mode() {
            colgrep::HookMode::Hybrid => {
                "plain colgrep, plus colgrep --agent for behaviour questions once installed"
            }
            colgrep::HookMode::Agent => "colgrep --agent as the search tool, once installed",
            colgrep::HookMode::Colgrep => "plain colgrep only",
        };
        println!(
            "✅ Hook mode set to {} ({what})",
            config.hook_mode().as_str()
        );
        changed = true;
    }

    // Set or clear hybrid alpha
    if let Some(a) = alpha {
        if a == 0.0 {
            config.clear_hybrid_alpha();
            println!("✅ Reset hybrid alpha to 0.60 (default)");
        } else {
            config.set_hybrid_alpha(a);
            println!("✅ Set hybrid alpha to {:.2}", config.get_hybrid_alpha());
        }
        changed = true;
    }

    // Set binary embedding storage or no_binary
    if binary {
        config.set_binary(true);
        println!("✅ Enabled binary embedding storage (~4x smaller indexes, faster search)");
        println!("   Existing indexes will be re-embedded on their next update.");
        println!("   ⚠️  Binary storage suits ≥96-dim embedding models; low-dim models");
        println!("   (like the default 48-dim LateOn-Code-edge) may lose ranking quality.");
        changed = true;
    } else if no_binary {
        config.clear_binary();
        println!("✅ Disabled binary embedding storage (residual codes are now default)");
        println!("   Existing binary indexes will be re-embedded on their next update.");
        changed = true;
    }

    // Handle extra ignore patterns
    if clear_ignore {
        config.clear_extra_ignore();
        println!("✅ Cleared all extra ignore patterns (using defaults only)");
        changed = true;
    }
    for pattern in &add_ignore {
        config.add_extra_ignore(pattern);
        println!("✅ Added ignore pattern: {}", pattern);
        changed = true;
    }
    for pattern in &remove_ignore {
        if config.remove_extra_ignore(pattern) {
            println!("✅ Removed ignore pattern: {}", pattern);
        } else {
            println!("⚠️  Ignore pattern not found: {}", pattern);
        }
        changed = true;
    }

    // Handle force-includes. An argument that resolves to an existing directory
    // inside an indexed project registers per-project (the only form that
    // overrides .gitignore); anything else is a global walk pattern.
    if clear_force_include {
        config.clear_force_include();
        config.clear_force_include_dirs();
        println!("✅ Cleared all force-include patterns and directory registrations");
        changed = true;
    }
    for raw in &add_force_include {
        let abs = resolve_dir_argument(raw);
        if abs.is_dir() {
            match find_enclosing_project(&abs) {
                Some((root, rel)) => {
                    if config.add_force_include_dir(&root, &rel) {
                        println!(
                            "✅ Force-including directory {} (project: {})",
                            rel.display(),
                            root.display()
                        );
                        println!(
                            "   Its files are indexed on the project's next update (e.g. colgrep init {}).",
                            root.display()
                        );
                    } else {
                        println!("✅ Directory already force-included: {}", abs.display());
                    }
                    changed = true;
                    continue;
                }
                None => {
                    println!(
                        "⚠️  {} is a directory but no indexed project contains it; adding as a global pattern instead",
                        abs.display()
                    );
                }
            }
        }
        config.add_force_include(raw);
        println!("✅ Added force-include pattern: {}", raw);
        changed = true;
    }
    for raw in &remove_force_include {
        let abs = resolve_dir_argument(raw);
        if remove_force_included_dir(&mut config, &abs) {
            println!("✅ Stopped force-including directory: {}", abs.display());
            println!("   Its files leave the project's index on its next update.");
        } else if config.remove_force_include(raw) {
            println!("✅ Removed force-include pattern: {}", raw);
        } else {
            println!("⚠️  Force-include not found: {}", raw);
        }
        changed = true;
    }

    if changed {
        config.save()?;
    }

    Ok(())
}

/// Absolutize a force-include argument for directory resolution. Prefer
/// canonicalization so the path matches the canonical roots registrations are
/// keyed by; a directory that no longer exists falls back to a lexical join
/// with the working directory.
fn resolve_dir_argument(raw: &str) -> PathBuf {
    std::fs::canonicalize(raw).unwrap_or_else(|_| {
        let path = Path::new(raw);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        }
    })
}

/// Resolve a `--cover` argument to (project root, root-relative subdir) against
/// every indexed project, preferring the deepest containing root. Deliberately
/// model-agnostic: coverage is a property of the project, not of one model's
/// index, so every model's scan honors it.
fn find_enclosing_project(abs: &Path) -> Option<(PathBuf, PathBuf)> {
    let data_dir = colgrep::get_colgrep_data_dir().ok()?;
    let mut best: Option<(PathBuf, PathBuf)> = None;
    let mut best_depth = 0;
    for entry in std::fs::read_dir(&data_dir).ok()?.filter_map(|e| e.ok()) {
        let index_dir = entry.path();
        if !index_dir.is_dir() {
            continue;
        }
        if let Ok(meta) = colgrep::ProjectMetadata::load(&index_dir) {
            if abs == meta.project_path {
                continue; // the project root itself needs no coverage
            }
            if let Ok(rel) = abs.strip_prefix(&meta.project_path) {
                let depth = meta.project_path.components().count();
                if depth > best_depth {
                    best_depth = depth;
                    best = Some((meta.project_path, rel.to_path_buf()));
                }
            }
        }
    }
    best
}

/// Remove the force-included directory registration `abs` points into,
/// matching it against every registered project root.
fn remove_force_included_dir(config: &mut Config, abs: &Path) -> bool {
    let roots: Vec<String> = config.force_include_dirs.keys().cloned().collect();
    let mut removed = false;
    for root in roots {
        if let Ok(rel) = abs.strip_prefix(Path::new(&root)) {
            removed |= config.remove_force_include_dir(Path::new(&root), rel);
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_parallel_setting_explicit() {
        let config = Config {
            parallel_sessions: Some(4),
            ..Default::default()
        };

        assert_eq!(format_parallel_setting(&config), "4");
    }

    #[test]
    fn test_format_parallel_setting_auto() {
        let config = Config::default();

        assert_eq!(format_parallel_setting(&config), "auto (runtime-resolved)");
    }

    #[test]
    fn test_format_batch_size_setting_explicit() {
        let config = Config {
            batch_size: Some(8),
            ..Default::default()
        };

        assert_eq!(format_batch_size_setting(&config), "8");
    }

    #[test]
    fn test_format_batch_size_setting_auto() {
        let config = Config::default();

        assert_eq!(
            format_batch_size_setting(&config),
            "auto (runtime-resolved)"
        );
    }
}
