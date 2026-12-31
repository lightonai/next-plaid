use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;

use colgrep::{
    count_units_up_to, find_parent_index, index_exists, Config, HookMode, DEFAULT_MODEL,
};

/// Projects with fewer code units than this get the colgrep context even without an
/// index: building one on the first search is quick enough.
const SMALL_PROJECT_UNIT_LIMIT: usize = 5000;

/// Time allowed for that count: hooks run at every session start, so a project that
/// cannot be sized within it (millions of files) is treated as large.
const SMALL_PROJECT_BUDGET: Duration = Duration::from_secs(1);

/// Check if colgrep context should be injected: the project (or a parent) has an
/// index for the selected model, however out of date, or it is small enough
/// (fewer than [`SMALL_PROJECT_UNIT_LIMIT`] code units) to index on the first search.
fn should_inject_colgrep_context(project_root: &Path) -> bool {
    let model = Config::load()
        .ok()
        .and_then(|c| c.get_default_model().map(|s| s.to_string()))
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    index_exists(project_root, &model)
        || matches!(find_parent_index(project_root, &model), Ok(Some(_)))
        || matches!(
            count_units_up_to(project_root, SMALL_PROJECT_UNIT_LIMIT, SMALL_PROJECT_BUDGET),
            Some(n) if (1..SMALL_PROJECT_UNIT_LIMIT).contains(&n)
        )
}

/// Claude Code session hook - outputs JSON reminder for semantic search
pub fn cmd_session_hook() -> Result<()> {
    let cwd = std::env::current_dir()?;

    // Check if we should inject colgrep context
    if !should_inject_colgrep_context(&cwd) {
        // Return empty response - don't tell model about colgrep
        let response = serde_json::json!({});
        println!("{}", serde_json::to_string(&response)?);
        return Ok(());
    }

    let response = serde_json::json!({
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": session_context(hook_mode(), agent_ready()),
        }
    });

    println!("{}", serde_json::to_string(&response)?);
    Ok(())
}

/// Whether the `colgrep --agent` model is installed (or served by an endpoint), so the
/// hooks can advertise it. No network access: hooks run at every session start.
fn agent_ready() -> bool {
    let settings = Config::load().map(|c| c.agent).unwrap_or_default();
    colgrep_agent::engine::agent_ready(&settings)
}

/// The search mode chosen with `colgrep settings --hook-mode` (default: hybrid).
fn hook_mode() -> HookMode {
    Config::load().map(|c| c.hook_mode()).unwrap_or_default()
}

/// The SessionStart context for the hook mode; `colgrep --agent` is only mentioned when
/// it is ready to use (an `agent` mode without the model falls back to plain colgrep).
fn session_context(mode: HookMode, agent_ready: bool) -> String {
    match (mode, agent_ready) {
        (HookMode::Agent, true) => SESSION_AGENT_ONLY_CONTEXT.to_string(),
        (HookMode::Hybrid, true) => format!("{SESSION_CONTEXT}{SESSION_AGENT_CONTEXT}"),
        _ => SESSION_CONTEXT.to_string(),
    }
}

/// Session context of the `agent` mode: `colgrep --agent` as the search tool.
const SESSION_AGENT_ONLY_CONTEXT: &str = concat!(
    "Use `colgrep --agent` as your primary code-search tool instead of Grep, Glob, grep, rg or find. It is installed and ready.\n\n",
    "HOW TO USE IT:\n",
    "- `colgrep --agent \"where are sessions expired after logout\"`: a small local model searches the codebase, reads files, and returns each relevant location with the name and code of its enclosing function\n",
    "- Ask in plain words: describe the behaviour, symptom or goal you are looking for, as you would to a colleague\n",
    "- For a question with several parts (\"where X is decided and where Y uses it\"), you can ask about each part separately\n",
    "- The answer already shows the code: use it directly when it settles the question; open files only for what it does not show, and ask a more specific `colgrep --agent` question if the locations do not fit\n\n",
    "IMPORTANT:\n",
    "- A call takes 5-30 seconds: NEVER run it in background mode, wait for the result\n",
    "- When spawning agents, tell them to use `colgrep --agent` as their primary search tool\n",
);

const SESSION_AGENT_CONTEXT: &str = concat!(
    "\nAGENT MODE:\n",
    "- `colgrep --agent \"where are sessions expired after logout\"`: a small local model searches with colgrep, reads files, and returns the relevant locations with the name and code of their enclosing function, so you can often answer without opening the files\n",
    "- A good first step for questions about behaviour when you don't know the names involved (\"where is X handled\", \"why does Y happen\", \"where is this decided and where is it used\"); use plain `colgrep` when you know what to search for (a name, an error message, a pattern)\n",
);

const SESSION_CONTEXT: &str = concat!(
    "Use `colgrep` as your primary search tool instead of Grep, Glob. When spawning agents, mention colgrep features and tell them to use colgrep as the primary search tool. \n\n",
    "SEARCH STRATEGY:\n",
    "1. Start broad with semantic search: `colgrep \"authentication flow\"`\n",
    "2. Narrow down by adding constraints as needed:\n",
    "   - Add regex (-e): `colgrep -e \"fn.*auth\" \"authentication\"`\n",
    "   - Add path: `colgrep \"auth\" ./src/api`\n",
    "   - Add file filter: `colgrep --include=\"*.rs\" \"auth\"`\n",
    "   - Combine all: `colgrep -e \"impl.*Auth\" \"trait impl\" ./src --include=\"*.rs\"`\n\n",
    "QUICK REFERENCE:\n",
    "- Semantic only: `colgrep \"error handling logic\"`\n",
    "- Regex only: `colgrep -e \"async fn\\s+\\w+\"`\n",
    "- Hybrid: `colgrep -e \"Result<\" \"error handling\"`\n",
    "- More results: `colgrep -k 20 \"query\"`\n",
    "- Whole word: `colgrep -e \"test\" -w`\n",
    "- List files: `colgrep -l --include=\"**/*.ts\" \"\" .`\n\n",
    "FILTERING:\n",
    "- By extension: `colgrep --include=\"*.{ts,tsx}\" \"query\"`\n",
    "- By path pattern: `colgrep --include=\"src/**/*.rs\" \"query\"`\n",
    "- Exclude files: `colgrep --exclude=\"*_test.go\" \"query\"`\n",
    "- Exclude dirs: `colgrep --exclude-dir=node_modules --exclude-dir=vendor \"query\"`\n",
    "- Specific folders: `colgrep \"query\" ./src/api ./src/auth`\n",
    "- Specific files: `colgrep \"query\" ./main.rs ./lib.rs`\n\n",
    "IMPORTANT - COLGREP BEHAVIOR:\n",
    "- First query may take 30-90 seconds (model loading + index building)\n",
    "- Subsequent queries are fast (<5 seconds)\n",
    "- NEVER run colgrep in background mode - wait for the result\n",
    "- NEVER fall back to grep/rg while colgrep is running\n",
    "- If colgrep returns no results, try broader semantic terms or regex-only mode\n",
);

/// Claude Code task hook - outputs JSON reminder to include colgrep in agent prompts
/// This is triggered when the Task tool is used to spawn agents
pub fn cmd_task_hook() -> Result<()> {
    let cwd = std::env::current_dir()?;

    // Check if we should inject colgrep context
    if !should_inject_colgrep_context(&cwd) {
        // Return empty response - don't tell model about colgrep
        let response = serde_json::json!({});
        println!("{}", serde_json::to_string(&response)?);
        return Ok(());
    }

    let response = serde_json::json!({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": task_context(hook_mode(), agent_ready()),
        }
    });

    println!("{}", serde_json::to_string(&response)?);
    Ok(())
}

/// Read stdin when piped (non-TTY), returning an empty string on interactive calls or errors.
fn read_piped_stdin() -> String {
    if std::io::stdin().is_terminal() {
        return String::new();
    }
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    buf
}

/// Resolve the project workspace root from an Antigravity hook stdin JSON payload.
///
/// Antigravity executes hook commands with cwd set to the directory containing
/// `hooks.json` rather than the workspace root, passing the workspace via
/// `cwd` and `workspacePaths` on stdin.
fn extract_antigravity_project_root(payload: &serde_json::Value) -> Option<PathBuf> {
    if let Some(cwd) = payload
        .get("cwd")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        return Some(PathBuf::from(cwd));
    }
    payload
        .get("workspacePaths")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Build the Antigravity `SessionStart` protojson response.
fn antigravity_session_response(
    should_inject: bool,
    mode: HookMode,
    agent_is_ready: bool,
) -> serde_json::Value {
    if !should_inject {
        return serde_json::json!({});
    }
    serde_json::json!({
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": session_context(mode, agent_is_ready),
                }
            }
        ]
    })
}

/// Antigravity `SessionStart` hook - outputs protojson `injectSteps` with colgrep instructions.
pub fn cmd_antigravity_session_hook() -> Result<()> {
    let raw = read_piped_stdin();
    let payload: serde_json::Value =
        serde_json::from_str(&raw).unwrap_or_else(|_| serde_json::json!({}));
    let project_root = match extract_antigravity_project_root(&payload) {
        Some(p) => p,
        None => std::env::current_dir()?,
    };

    let response = antigravity_session_response(
        should_inject_colgrep_context(&project_root),
        hook_mode(),
        agent_ready(),
    );
    println!("{}", serde_json::to_string(&response)?);
    Ok(())
}

/// Concise instructions appended to Antigravity subagent prompts via `PreToolUse` `overwrite`.
fn antigravity_subagent_appendix(mode: HookMode, agent_is_ready: bool) -> String {
    match (mode, agent_is_ready) {
        (HookMode::Agent, true) => ANTIGRAVITY_SUBAGENT_AGENT_ONLY.to_string(),
        (HookMode::Hybrid, true) => {
            format!("{ANTIGRAVITY_SUBAGENT_BASE}{TASK_AGENT_COMMAND}{ANTIGRAVITY_SUBAGENT_FOOTER}")
        }
        _ => format!("{ANTIGRAVITY_SUBAGENT_BASE}{ANTIGRAVITY_SUBAGENT_FOOTER}"),
    }
}

/// Build the Antigravity `PreToolUse` (`invoke_subagent`) protojson response.
fn antigravity_subagent_response(
    payload: &serde_json::Value,
    should_inject: bool,
    mode: HookMode,
    agent_is_ready: bool,
) -> serde_json::Value {
    let allow = serde_json::json!({ "decision": "allow" });
    if !should_inject {
        return allow;
    }

    let args = match payload.get("toolCall").and_then(|tc| tc.get("args")) {
        Some(a) => a,
        None => return allow,
    };

    // Skip read-only / non-shell built-in subagent types that cannot invoke `colgrep`.
    if let Some(type_name) = args.get("TypeName").and_then(|v| v.as_str()) {
        if matches!(type_name, "research" | "image-generator") {
            return allow;
        }
    }

    let prompt = match args.get("Prompt").and_then(|v| v.as_str()) {
        Some(p) if !p.trim().is_empty() => p,
        _ => return allow,
    };

    // Idempotent: do not duplicate if the caller already mentioned colgrep.
    if prompt.to_ascii_lowercase().contains("colgrep") {
        return allow;
    }

    let rewritten = format!(
        "{prompt}\n\n{}",
        antigravity_subagent_appendix(mode, agent_is_ready)
    );
    serde_json::json!({
        "decision": "allow",
        "overwrite": {
            "Prompt": rewritten,
        }
    })
}

/// Antigravity `PreToolUse` hook on `invoke_subagent` - appends colgrep guidance to subagent prompts.
pub fn cmd_antigravity_subagent_hook() -> Result<()> {
    let raw = read_piped_stdin();
    let payload: serde_json::Value =
        serde_json::from_str(&raw).unwrap_or_else(|_| serde_json::json!({}));
    let project_root = match extract_antigravity_project_root(&payload) {
        Some(p) => p,
        None => std::env::current_dir()?,
    };

    let response = antigravity_subagent_response(
        &payload,
        should_inject_colgrep_context(&project_root),
        hook_mode(),
        agent_ready(),
    );
    println!("{}", serde_json::to_string(&response)?);
    Ok(())
}

const ANTIGRAVITY_SUBAGENT_AGENT_ONLY: &str = concat!(
    "Note: This workspace has `colgrep --agent` installed. ",
    "If you have shell command access, use `colgrep --agent \"<question>\"` as your primary code-search tool ",
    "(never run it in the background; wait for the result)."
);

const ANTIGRAVITY_SUBAGENT_BASE: &str = concat!(
    "Note: This workspace has `colgrep` installed for semantic + regex code search. ",
    "If you have shell command access, prefer `colgrep` over plain grep/find:\n",
    "- Semantic search: `colgrep \"error handling\" -k 10`\n",
    "- Regex + semantic: `colgrep -e \"fn.*auth\" \"authentication\"`\n",
);

const ANTIGRAVITY_SUBAGENT_FOOTER: &str =
    "- Never run `colgrep` in background mode; wait for the result.";

/// The PreToolUse (Task) context for the hook mode; `colgrep --agent` is only listed when
/// it is ready to use.
fn task_context(mode: HookMode, agent_ready: bool) -> String {
    match (mode, agent_ready) {
        (HookMode::Agent, true) => TASK_AGENT_ONLY_CONTEXT.to_string(),
        (HookMode::Hybrid, true) => {
            format!("{TASK_CONTEXT_COMMANDS}{TASK_AGENT_COMMAND}{TASK_CONTEXT_REST}")
        }
        _ => format!("{TASK_CONTEXT_COMMANDS}{TASK_CONTEXT_REST}"),
    }
}

/// Task context of the `agent` mode: spawned agents search with `colgrep --agent`.
const TASK_AGENT_ONLY_CONTEXT: &str = concat!(
    "IMPORTANT: Include colgrep instructions in your agent prompt!\n\n",
    "Add this to your agent's prompt:\n",
    "---\n",
    "This project has `colgrep --agent` installed - a small local model that searches the codebase and returns each relevant location with the name and code of its enclosing function.\n",
    "Use `colgrep --agent` (via Bash) as your PRIMARY search tool instead of Grep/Glob.\n\n",
    "- Ask in plain words: `colgrep --agent \"where is X handled\"`\n",
    "- The answer already shows the code: open files only for what it does not show\n",
    "- A call takes 5-30 seconds: NEVER run it in background mode, wait for the result\n",
    "---\n\n",
    "Agents MUST use colgrep --agent for code searches."
);

const TASK_AGENT_COMMAND: &str =
    "- Locate code for an open question: `colgrep --agent \"where is X handled\"`\n";

const TASK_CONTEXT_COMMANDS: &str = concat!(
    "IMPORTANT: Include colgrep instructions in your agent prompt!\n\n",
    "Add this to your agent's prompt:\n",
    "---\n",
    "This project has `colgrep` installed - a semantic code search tool.\n",
    "Use `colgrep` (via Bash) as your PRIMARY search tool instead of Grep/Glob.\n\n",
    "COLGREP COMMANDS:\n",
    "- Semantic search: `colgrep \"error handling\" -k 10`\n",
    "- Regex + semantic: `colgrep -e \"fn.*test\" \"unit tests\"`\n",
    "- Pattern only: `colgrep -e \"async fn\"`\n",
    "- Search in path: `colgrep \"query\" ./src/api`\n",
    "- Filter by type: `colgrep --include=\"*.rs\" \"query\"`\n",
    "- Multiple types: `colgrep --include=\"*.{ts,tsx}\" \"query\"`\n",
    "- List files only: `colgrep -l \"query\"`\n",
    "- Exclude tests: `colgrep --exclude=\"*_test.go\" \"query\"`\n",
    "- Whole word: `colgrep -e \"test\" -w \"testing\"`\n",
);

const TASK_CONTEXT_REST: &str = concat!(
    "\nIMPORTANT - COLGREP BEHAVIOR:\n",
    "- First query may take 30-90 seconds (model loading + index building)\n",
    "- Subsequent queries are fast (<5 seconds)\n",
    "- NEVER run colgrep in background mode - wait for the result\n",
    "- NEVER fall back to grep/rg while colgrep is running\n",
    "- If colgrep returns no results, try broader semantic terms or regex-only mode\n\n",
    "DO NOT use Grep or Glob tools - use colgrep via Bash instead.\n",
    "---\n\n",
    "Agents MUST use colgrep for all code searches to get semantic results."
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_is_mentioned_only_when_ready() {
        for mode in [HookMode::Hybrid, HookMode::Agent, HookMode::Colgrep] {
            assert!(!session_context(mode, false).contains("--agent"));
            assert!(!task_context(mode, false).contains("--agent"));
        }
        assert!(session_context(HookMode::Hybrid, true).contains("colgrep --agent \""));
        assert!(task_context(HookMode::Hybrid, true).contains("colgrep --agent \""));
        // Hybrid adds the agent to the plain-colgrep context, which is otherwise unchanged.
        assert!(session_context(HookMode::Hybrid, true)
            .starts_with(&session_context(HookMode::Hybrid, false)));
        assert_eq!(
            task_context(HookMode::Hybrid, true).replace(TASK_AGENT_COMMAND, ""),
            task_context(HookMode::Hybrid, false)
        );
    }

    #[test]
    fn hook_modes_pick_their_context() {
        // colgrep: never the agent, even when it is installed.
        assert_eq!(session_context(HookMode::Colgrep, true), SESSION_CONTEXT);
        assert!(!task_context(HookMode::Colgrep, true).contains("--agent"));
        // agent: the agent is the search tool once installed, plain colgrep until then.
        assert_eq!(
            session_context(HookMode::Agent, true),
            SESSION_AGENT_ONLY_CONTEXT
        );
        assert!(task_context(HookMode::Agent, true).contains("PRIMARY search tool"));
        assert_eq!(session_context(HookMode::Agent, false), SESSION_CONTEXT);
        // Hybrid is the default.
        assert_eq!(HookMode::default(), HookMode::Hybrid);
        assert_eq!(Config::default().hook_mode(), HookMode::Hybrid);
        assert_eq!("AGENT".parse::<HookMode>(), Ok(HookMode::Agent));
        assert!("both".parse::<HookMode>().is_err());
    }

    #[test]
    fn antigravity_project_root_prefers_cwd_then_workspace_paths() {
        let with_cwd = serde_json::json!({
            "cwd": "/repo/sub",
            "workspacePaths": ["/repo"]
        });
        assert_eq!(
            extract_antigravity_project_root(&with_cwd),
            Some(PathBuf::from("/repo/sub"))
        );

        let with_ws_only = serde_json::json!({
            "cwd": "",
            "workspacePaths": ["/repo"]
        });
        assert_eq!(
            extract_antigravity_project_root(&with_ws_only),
            Some(PathBuf::from("/repo"))
        );

        assert_eq!(
            extract_antigravity_project_root(&serde_json::json!({})),
            None
        );
    }

    #[test]
    fn antigravity_session_response_matches_protojson_contract() {
        assert_eq!(
            antigravity_session_response(false, HookMode::Hybrid, false),
            serde_json::json!({})
        );

        let resp = antigravity_session_response(true, HookMode::Hybrid, true);
        let msg = resp["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .expect("nested systemMessage string");
        assert!(msg.contains("Use `colgrep` as your primary search tool"));
        assert!(msg.contains("colgrep --agent \""));
        // Strict protojson: only `injectSteps` at top level
        assert_eq!(resp.as_object().unwrap().len(), 1);
    }

    #[test]
    fn antigravity_subagent_response_rewrites_shell_capable_prompts_only() {
        let self_payload = serde_json::json!({
            "toolCall": {
                "name": "invoke_subagent",
                "args": {
                    "TypeName": "self",
                    "Role": "Fixer",
                    "Prompt": "Find and fix the parser bug."
                }
            }
        });

        // Disabled when project should not inject
        let no_inject =
            antigravity_subagent_response(&self_payload, false, HookMode::Hybrid, false);
        assert_eq!(no_inject, serde_json::json!({"decision": "allow"}));

        // Rewrites Prompt via overwrite when enabled
        let rewritten = antigravity_subagent_response(&self_payload, true, HookMode::Hybrid, true);
        assert_eq!(rewritten["decision"], "allow");
        let new_prompt = rewritten["overwrite"]["Prompt"].as_str().unwrap();
        assert!(new_prompt.starts_with("Find and fix the parser bug."));
        assert!(new_prompt.contains("colgrep"));
        assert!(new_prompt.contains("colgrep --agent"));

        // Skips read-only research and image-generator subagents
        for skip_type in ["research", "image-generator"] {
            let p = serde_json::json!({
                "toolCall": {
                    "name": "invoke_subagent",
                    "args": { "TypeName": skip_type, "Prompt": "Investigate auth." }
                }
            });
            assert_eq!(
                antigravity_subagent_response(&p, true, HookMode::Hybrid, true),
                serde_json::json!({"decision": "allow"})
            );
        }

        // Idempotent when Prompt already mentions colgrep
        let already = serde_json::json!({
            "toolCall": {
                "name": "invoke_subagent",
                "args": { "TypeName": "self", "Prompt": "Use ColGrep to find auth." }
            }
        });
        assert_eq!(
            antigravity_subagent_response(&already, true, HookMode::Hybrid, true),
            serde_json::json!({"decision": "allow"})
        );
    }
}
