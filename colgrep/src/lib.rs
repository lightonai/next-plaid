//! colgrep: Semantic code search powered by ColBERT
//!
//! This crate provides semantic code search using:
//! - **next-plaid** - Multi-vector search (ColBERT/PLAID)
//! - **next-plaid-onnx** - ONNX-based ColBERT encoding
//! - **tree-sitter** - Multi-language code parsing

pub mod acceleration;
pub mod color;
pub mod config;
pub mod embed;
pub mod index;
pub mod install;
pub mod model;
pub mod onnx_runtime;
pub mod parser;
pub mod ranking;
pub mod signal;
pub mod stderr;

pub use config::{
    Config, HookMode, DEFAULT_BATCH_SIZE, DEFAULT_MAX_RECURSION_DEPTH, DEFAULT_POOL_FACTOR,
};
pub use embed::build_embedding_text;
pub use index::paths::{
    acquire_index_lock, find_parent_index, get_colgrep_data_dir, get_index_dir_for_project,
    get_vector_index_path, ParentIndexInfo, ProjectMetadata,
};
pub use index::state::IndexState;
pub use index::{
    bre_to_ere, count_units_up_to, escape_literal_braces, index_exists, path_contains_ignored_dir,
    scan_project_files, scan_reaches_subdir, IndexBuilder, SearchResult, Searcher, UnitMatch,
    UpdatePlan, UpdateStats, CONFIRMATION_THRESHOLD,
};
pub use model::{ensure_model, resolve_quantized, DEFAULT_MODEL};
pub use onnx_runtime::{ensure_onnx_runtime, is_cudnn_available, prepare_cuda_library_path};
pub use parser::{
    build_call_graph, detect_language, detect_language_with_content, extract_units, is_text_format,
    CodeUnit, Language, UnitType,
};

// Install commands for AI coding tools
pub use install::{
    install_antigravity, install_claude_code, install_codex, install_copilot, install_hermes,
    install_kimi, install_opencode, install_pi, uninstall_all, uninstall_antigravity,
    uninstall_claude_code, uninstall_codex, uninstall_copilot, uninstall_hermes, uninstall_kimi,
    uninstall_opencode, uninstall_pi,
};

// Signal handling
pub use signal::{
    check_interrupted, exit_immediately_on_interrupt, is_interrupted,
    is_interrupted_outside_critical, setup_signal_handler, CriticalSectionGuard,
};
