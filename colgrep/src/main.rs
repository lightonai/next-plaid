mod cli;
mod commands;
mod display;
mod scoring;

use std::path::PathBuf;

use anyhow::Result;
use clap::{CommandFactory, Parser};
use rayon::ThreadPoolBuilder;

use colgrep::{
    acceleration::{apply_acceleration_mode, env_acceleration_mode, AccelerationMode},
    color, install_antigravity, install_claude_code, install_codex, install_copilot,
    install_hermes, install_kimi, install_opencode, install_pi, setup_signal_handler,
    uninstall_all, uninstall_antigravity, uninstall_claude_code, uninstall_codex,
    uninstall_copilot, uninstall_hermes, uninstall_kimi, uninstall_opencode, uninstall_pi, Config,
};

use cli::{Cli, Commands};
use commands::{
    cmd_agent, cmd_antigravity_session_hook, cmd_antigravity_subagent_hook, cmd_clear, cmd_config,
    cmd_init, cmd_install_agent, cmd_reset_stats, cmd_search, cmd_session_hook, cmd_set_model,
    cmd_stats, cmd_status, cmd_task_hook, cmd_update, InitOptions,
};

/// Apply the persisted CoreML model cache directory (issue #129).
///
/// When configured via `colgrep settings --coreml-cache-dir`, export it as
/// `NEXT_PLAID_COREML_CACHE_DIR` so the ONNX layer points CoreML at a stable,
/// writable directory instead of `$TMPDIR` (which is rootless-restricted on some
/// macOS setups). An explicit environment variable always wins; when neither is
/// set, default behavior is unchanged.
///
/// Runs once at startup before any ONNX session is built and before worker threads
/// spawn, so the `set_var` here is safe.
fn apply_coreml_cache_dir() {
    if std::env::var_os("NEXT_PLAID_COREML_CACHE_DIR").is_some() {
        return; // explicit environment override wins
    }
    if let Ok(config) = Config::load() {
        if let Some(dir) = config.coreml_cache_dir() {
            if !dir.trim().is_empty() {
                std::env::set_var("NEXT_PLAID_COREML_CACHE_DIR", dir);
            }
        }
    }
}

/// Whether a query positional given alongside `-e` is actually a misplaced PATH argument.
///
/// `colgrep -e pattern ./src` parses `./src` into the query slot, so a path-shaped query
/// is moved back into the paths — but only when it could really be a path: it exists on
/// disk, or it is a whitespace-free token shaped like a path (so a mistyped `./sr` still
/// errors as a path instead of silently becoming a search). A natural-language query
/// that merely mentions a path ("proxy auth on retries/redirects") stays a query.
fn query_is_misplaced_path(query: &str) -> bool {
    let path_shaped = query.starts_with('.')
        || query.starts_with('/')
        || query.starts_with('~')
        || query.contains('/')
        || query.contains('\\');
    if !path_shaped {
        return false;
    }
    std::path::Path::new(query).exists() || !query.chars().any(char::is_whitespace)
}

/// `colgrep ... | head` closes stdout before all results are printed: exit quietly, like
/// grep, instead of panicking. SIGPIPE stays ignored so pipes and sockets to child
/// processes (the agent's model server, sandboxed commands) keep returning errors.
fn exit_quietly_on_closed_stdout() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info.payload();
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("");
        if message.starts_with("failed printing to stdout") && message.contains("Broken pipe") {
            std::process::exit(0);
        }
        default_hook(info);
    }));
}

fn main() -> Result<()> {
    exit_quietly_on_closed_stdout();

    // Set up Ctrl+C handler for graceful interruption during indexing
    // This is non-fatal if it fails (e.g., in environments without signal support)
    let _ = setup_signal_handler();

    init_global_rayon_pool();

    let cli = Cli::parse();

    let saved_config = Config::load().unwrap_or_default();

    // Resolve --color once, before any output, so both the `colored` crate and the syntect
    // highlighter agree on whether to emit ANSI escapes.
    color::init(cli.color.unwrap_or_else(|| saved_config.get_color()));

    let env_mode = env_acceleration_mode()?;
    let is_settings_cmd = matches!(cli.command, Some(Commands::Settings(_)));
    let acceleration_mode = if is_settings_cmd {
        env_mode
    } else if cli.force_cpu {
        AccelerationMode::ForceCpu
    } else if cli.force_gpu {
        AccelerationMode::ForceGpu
    } else if env_mode != AccelerationMode::Auto {
        env_mode
    } else {
        saved_config.get_acceleration_mode()
    };
    apply_acceleration_mode(acceleration_mode);
    apply_coreml_cache_dir();
    // Before any work or prompt: this may re-exec the process (CUDA builds on Linux).
    colgrep::prepare_cuda_library_path()?;

    // Handle global flags before subcommands
    if cli.install_agent {
        return cmd_install_agent(acceleration_mode == AccelerationMode::ForceCpu);
    }

    if cli.install_claude_code {
        return install_claude_code();
    }

    if cli.uninstall_claude_code {
        return uninstall_claude_code();
    }

    if cli.install_opencode {
        return install_opencode();
    }

    if cli.uninstall_opencode {
        return uninstall_opencode();
    }

    if cli.install_codex {
        return install_codex();
    }

    if cli.uninstall_codex {
        return uninstall_codex();
    }

    if cli.install_copilot {
        return install_copilot();
    }

    if cli.uninstall_copilot {
        return uninstall_copilot();
    }

    if cli.install_hermes {
        return install_hermes();
    }

    if cli.uninstall_hermes {
        return uninstall_hermes();
    }

    if cli.install_antigravity {
        return install_antigravity();
    }

    if cli.uninstall_antigravity {
        return uninstall_antigravity();
    }

    if cli.install_kimi {
        return install_kimi();
    }

    if cli.uninstall_kimi {
        return uninstall_kimi();
    }

    if cli.install_pi {
        return install_pi();
    }

    if cli.uninstall_pi {
        return uninstall_pi();
    }

    if cli.uninstall {
        return uninstall_all();
    }

    if cli.session_hook {
        return cmd_session_hook();
    }

    if cli.task_hook {
        return cmd_task_hook();
    }

    if cli.antigravity_session_hook {
        return cmd_antigravity_session_hook();
    }

    if cli.antigravity_subagent_hook {
        return cmd_antigravity_subagent_hook();
    }

    if cli.stats {
        return cmd_stats();
    }

    if cli.reset_stats {
        return cmd_reset_stats();
    }

    // ONNX Runtime initialization is deferred to ensure_model_created() in index/mod.rs.
    // This lets us pick CPU vs GPU based on actual batch size (small batches < 300 units
    // use CPU to avoid ~25-30s CUDA library load). Commands that don't need the model
    // (Status, Clear, SetModel, Settings) skip ONNX entirely.
    let _ = &cli.command; // Suppress unused warning

    match cli.command {
        Some(Commands::Search(args)) => {
            let cli::SearchArgs {
                query,
                paths,
                top_k,
                model,
                json,
                recursive: _,
                include_patterns,
                files_only,
                show_content,
                context_lines,
                text_pattern,
                extended_regexp,
                fixed_strings,
                word_regexp,
                case_sensitive,
                exclude_patterns,
                exclude_dirs,
                code_only,
                no_fts,
                alpha,
                no_pool,
                pool_factor,
                auto_confirm,
                static_batch,
                no_update,
            } = *args;
            // If only -e pattern is given without a query, use the pattern as the query too
            let original_query = query.clone();
            let query = query.or_else(|| text_pattern.clone());
            if let Some(query) = query {
                // Helper to check if a string looks like a path
                let looks_like_path = |s: &str| {
                    s.starts_with('.')
                        || s.starts_with('/')
                        || s.starts_with('~')
                        || s.contains('/')
                        || s.contains('\\')
                };

                // Check if -e was provided and the "query" looks like a path
                // e.g., `colgrep search -e "pattern" ./src` parses as query="./src", paths=[]
                // We want: query="pattern", paths=["./src"]
                let (final_query, final_paths, final_text_pattern) = if text_pattern.is_some()
                    && original_query.is_some()
                    && query_is_misplaced_path(&query)
                {
                    // The "query" is actually a path - use text_pattern as query
                    let text_pattern_str = text_pattern.clone().unwrap();
                    let mut new_paths = paths;
                    new_paths.insert(0, PathBuf::from(&query)); // Add the misplaced "query" as first path
                    (text_pattern_str, new_paths, text_pattern)
                } else if text_pattern.is_none()
                    && !paths.is_empty()
                    && !paths[0].exists()
                    && !looks_like_path(&paths[0].to_string_lossy())
                {
                    // Check if first "path" is actually a semantic query
                    // e.g., `colgrep search "pattern" "semantic query"` should be interpreted as
                    // `colgrep search -e "pattern" "semantic query"`
                    // e.g., `colgrep search "pattern" "semantic query" ./src ./lib` should be interpreted as
                    // `colgrep search -e "pattern" "semantic query" ./src ./lib`
                    let path_str = paths[0].to_string_lossy().to_string();
                    let remaining_paths: Vec<PathBuf> = paths.into_iter().skip(1).collect();

                    // Use remaining paths if any exist, otherwise default to current directory
                    let actual_paths = if remaining_paths.is_empty() {
                        vec![PathBuf::from(".")]
                    } else {
                        remaining_paths
                    };

                    // Reinterpret: first arg becomes -e pattern, second becomes semantic query
                    (path_str, actual_paths, Some(query))
                } else if text_pattern.is_none()
                    && !paths.is_empty()
                    && !paths[0].exists()
                    && looks_like_path(&paths[0].to_string_lossy())
                {
                    // First path looks like a path but doesn't exist - keep as-is for error reporting
                    (query, paths, text_pattern)
                } else {
                    // Normal case: use paths as-is
                    let final_paths = if paths.is_empty() {
                        vec![PathBuf::from(".")]
                    } else {
                        paths
                    };
                    (query, final_paths, text_pattern)
                };

                // Default k: 10 if -n is provided, 15 otherwise
                let default_k = if context_lines.is_some() { 10 } else { 15 };

                cmd_search(
                    &final_query,
                    &final_paths,
                    top_k,
                    default_k,
                    model.as_deref(),
                    json,
                    &include_patterns,
                    files_only,
                    show_content,
                    context_lines, // Pass raw Option to detect explicit -n flag
                    final_text_pattern.as_deref(),
                    extended_regexp,
                    fixed_strings,
                    word_regexp,
                    case_sensitive,
                    &exclude_patterns,
                    &exclude_dirs,
                    code_only,
                    no_fts,
                    alpha,
                    pool_factor,
                    no_pool,
                    auto_confirm,
                    static_batch,
                    no_update,
                )
            } else {
                // No query or text_pattern provided - show help
                Cli::command().print_help()?;
                println!();
                Ok(())
            }
        }
        Some(Commands::Init {
            path,
            model,
            dry_run,
            no_pool,
            pool_factor,
            auto_confirm,
            batch_size,
            encode_batch_size,
            index_chunk_size,
            static_batch,
        }) => cmd_init(
            &path,
            InitOptions {
                cli_model: model.as_deref(),
                dry_run,
                no_pool,
                pool_factor,
                auto_confirm,
                batch_size,
                encode_batch_size,
                index_chunk_size,
                static_batch,
            },
        ),
        Some(Commands::Update) => cmd_update(),
        Some(Commands::Status { path }) => cmd_status(&path),
        Some(Commands::Clear { path, all }) => cmd_clear(&path, all),
        Some(Commands::SetModel { model }) => cmd_set_model(&model),
        Some(Commands::Settings(args)) => {
            let cli::SettingsArgs {
                default_k,
                default_n,
                fp32,
                int8,
                default_precision,
                default_acceleration,
                coreml_cache_dir,
                clear_coreml_cache_dir,
                pool_factor,
                parallel_sessions,
                batch_size,
                max_recursion_depth,
                verbose,
                no_verbose,
                relative_paths,
                no_relative_paths,
                hybrid_search,
                no_hybrid_search,
                hook_mode,
                alpha,
                binary,
                no_binary,
                add_ignore,
                remove_ignore,
                add_force_include,
                remove_force_include,
                clear_ignore,
                clear_force_include,
                agent,
            } = *args;
            cmd_config(
                default_k,
                default_n,
                fp32,
                int8,
                default_precision,
                cli.force_cpu,
                cli.force_gpu,
                default_acceleration,
                cli.color,
                coreml_cache_dir,
                clear_coreml_cache_dir,
                pool_factor,
                parallel_sessions,
                batch_size,
                max_recursion_depth,
                verbose,
                no_verbose,
                relative_paths,
                no_relative_paths,
                hybrid_search,
                no_hybrid_search,
                hook_mode,
                alpha,
                binary,
                no_binary,
                add_ignore,
                remove_ignore,
                add_force_include,
                remove_force_include,
                clear_ignore,
                clear_force_include,
                agent,
            )
        }
        None if cli.agent => match cli.query {
            Some(task) => cmd_agent(
                &task,
                &cli.paths,
                cli.model.as_deref(),
                cli.json,
                cli.files_only,
                cli.show_content,
                cli.context_lines,
                cli.auto_confirm,
                cli.no_update,
                acceleration_mode == AccelerationMode::ForceCpu,
            ),
            None => anyhow::bail!(
                "--agent needs a query, e.g. colgrep --agent \"where are sessions expired\""
            ),
        },
        None => {
            // Default: run search if query is provided
            // If only -e pattern is given without a query, use the pattern as the query too
            let original_query = cli.query.clone();
            let query = cli.query.or_else(|| cli.text_pattern.clone());
            if let Some(query) = query {
                // Helper to check if a string looks like a path
                let looks_like_path = |s: &str| {
                    s.starts_with('.')
                        || s.starts_with('/')
                        || s.starts_with('~')
                        || s.contains('/')
                        || s.contains('\\')
                };

                // Check if -e was provided and the "query" looks like a path
                // e.g., `colgrep -e "pattern" ./src` parses as query="./src", paths=[]
                // We want: query="pattern", paths=["./src"]
                let (final_query, final_paths, final_text_pattern) = if cli.text_pattern.is_some()
                    && original_query.is_some()
                    && query_is_misplaced_path(&query)
                {
                    // The "query" is actually a path - use text_pattern as query
                    let text_pattern = cli.text_pattern.clone().unwrap();
                    let mut paths = cli.paths;
                    paths.insert(0, PathBuf::from(&query)); // Add the misplaced "query" as first path
                    (text_pattern, paths, cli.text_pattern)
                } else if cli.text_pattern.is_none()
                    && !cli.paths.is_empty()
                    && !cli.paths[0].exists()
                    && !looks_like_path(&cli.paths[0].to_string_lossy())
                {
                    // Check if first "path" is actually a semantic query
                    // e.g., `colgrep "pattern" "semantic query"` should be interpreted as
                    // `colgrep -e "pattern" "semantic query"`
                    // e.g., `colgrep "pattern" "semantic query" ./src ./lib` should be interpreted as
                    // `colgrep -e "pattern" "semantic query" ./src ./lib`
                    let path_str = cli.paths[0].to_string_lossy().to_string();
                    let remaining_paths: Vec<PathBuf> = cli.paths.into_iter().skip(1).collect();

                    // Use remaining paths if any exist, otherwise default to current directory
                    let actual_paths = if remaining_paths.is_empty() {
                        vec![PathBuf::from(".")]
                    } else {
                        remaining_paths
                    };

                    // Reinterpret: first arg becomes -e pattern, second becomes semantic query
                    (path_str, actual_paths, Some(query))
                } else if cli.text_pattern.is_none()
                    && !cli.paths.is_empty()
                    && !cli.paths[0].exists()
                    && looks_like_path(&cli.paths[0].to_string_lossy())
                {
                    // First path looks like a path but doesn't exist - keep as-is for error reporting
                    (query, cli.paths, cli.text_pattern)
                } else {
                    // Normal case: use paths as-is
                    let paths = if cli.paths.is_empty() {
                        vec![PathBuf::from(".")]
                    } else {
                        cli.paths
                    };
                    (query, paths, cli.text_pattern)
                };

                // Default k: 10 if -n is provided, 15 otherwise
                let default_k = if cli.context_lines.is_some() { 10 } else { 15 };

                cmd_search(
                    &final_query,
                    &final_paths,
                    cli.top_k,
                    default_k,
                    cli.model.as_deref(),
                    cli.json,
                    &cli.include_patterns,
                    cli.files_only,
                    cli.show_content,
                    cli.context_lines, // Pass raw Option to detect explicit -n flag
                    final_text_pattern.as_deref(),
                    cli.extended_regexp,
                    cli.fixed_strings,
                    cli.word_regexp,
                    cli.case_sensitive,
                    &cli.exclude_patterns,
                    &cli.exclude_dirs,
                    cli.code_only,
                    cli.no_fts,
                    cli.alpha,
                    cli.pool_factor,
                    cli.no_pool,
                    cli.auto_confirm,
                    false,
                    cli.no_update,
                )
            } else {
                // No query provided - show help
                Cli::command().print_help()?;
                println!();
                Ok(())
            }
        }
    }
}

fn init_global_rayon_pool() {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }

    let available = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let configured = available.saturating_sub(4).max(1);

    let _ = ThreadPoolBuilder::new()
        .num_threads(configured)
        .thread_name(|idx| format!("next-plaid-rayon-{idx}"))
        .build_global();
}

#[cfg(test)]
mod tests {
    use super::query_is_misplaced_path;

    #[test]
    fn a_prose_query_mentioning_a_path_is_not_a_path() {
        assert!(!query_is_misplaced_path("proxy auth on retries/redirects"));
        assert!(!query_is_misplaced_path(
            "update docs/readme for the new flag"
        ));
    }

    #[test]
    fn a_plain_query_without_path_shape_is_not_a_path() {
        assert!(!query_is_misplaced_path("connection pooling"));
    }

    #[test]
    fn an_existing_path_is_a_path_even_with_spaces() {
        let dir = std::env::temp_dir().join("colgrep test dir with spaces");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(query_is_misplaced_path(dir.to_str().unwrap()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_whitespace_free_path_shaped_token_stays_a_path_even_when_missing() {
        // Preserves the "Path does not exist" error for a mistyped path argument.
        assert!(query_is_misplaced_path("./no-such-dir"));
        assert!(query_is_misplaced_path("src/missing.rs"));
    }
}
