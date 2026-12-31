use anyhow::{Context, Result};
use colored::Colorize;
use std::fs;
use std::path::{Path, PathBuf};

/// Marker to identify legacy colgrep section in AGENTS.md
const COLGREP_MARKER_START: &str = "<!-- COLGREP_START -->";
const COLGREP_MARKER_END: &str = "<!-- COLGREP_END -->";

/// OpenCode plugin (`~/.config/opencode/plugins/colgrep.js`).
///
/// Zero external npm dependencies (uses only Node's built-in `node:child_process`)
/// so OpenCode loads it natively at startup without requiring `bun install`.
/// Delegates project detection, `--hook-mode`, and `--agent` availability to
/// `colgrep --session-hook` once per project directory and fails open on errors.
const OPENCODE_PLUGIN_JS: &str = r#"// Managed by `colgrep --install-opencode`. Remove with `colgrep --uninstall-opencode`.
import { execFileSync } from "node:child_process";

function loadColgrepContext(cwd) {
  try {
    const out = execFileSync("colgrep", ["--session-hook"], {
      cwd,
      encoding: "utf8",
      timeout: 5000,
      stdio: ["ignore", "pipe", "ignore"],
    });
    const parsed = JSON.parse(out);
    return parsed?.hookSpecificOutput?.additionalContext || "";
  } catch {
    return "";
  }
}

export const ColgrepPlugin = async ({ directory, worktree } = {}) => {
  const projectDir = worktree || directory || process.cwd();
  let cachedContext = null;

  function getContext() {
    if (cachedContext === null) {
      cachedContext = loadColgrepContext(projectDir);
    }
    return cachedContext;
  }

  return {
    "experimental.chat.system.transform": async (_input, output) => {
      const ctx = getContext();
      if (ctx && Array.isArray(output?.system)) {
        output.system.push(ctx);
      }
    },
    "experimental.session.compacting": async (_input, output) => {
      const ctx = getContext();
      if (ctx && Array.isArray(output?.context)) {
        output.context.push(ctx);
      }
    },
    "tool.execute.before": async (input, output) => {
      if (input?.tool !== "task") return;
      const ctx = getContext();
      if (!ctx) return;
      const prompt = output?.args?.prompt;
      if (typeof prompt === "string" && !prompt.toLowerCase().includes("colgrep")) {
        const useAgent = ctx.includes("colgrep --agent");
        const note = useAgent
          ? "Note: This workspace has `colgrep` (and `colgrep --agent`) installed. Use `colgrep` via bash as your primary code-search tool instead of grep/glob (never run it in the background)."
          : "Note: This workspace has `colgrep` installed. Use `colgrep` via bash as your primary code-search tool instead of grep/glob (never run it in the background).";
        output.args.prompt = `${prompt}\n\n${note}`;
      }
    },
  };
};
"#;

/// Get the OpenCode config directory (`$OPENCODE_CONFIG_DIR` or `~/.config/opencode`).
fn get_opencode_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("OPENCODE_CONFIG_DIR") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    let home = dirs::home_dir().context("Could not determine home directory")?;
    Ok(home.join(".config").join("opencode"))
}

fn plugin_path_in(opencode_dir: &Path) -> PathBuf {
    opencode_dir.join("plugins").join("colgrep.js")
}

fn skill_dir_in(opencode_dir: &Path) -> PathBuf {
    opencode_dir.join("skills").join("colgrep")
}

fn agents_md_path_in(opencode_dir: &Path) -> PathBuf {
    opencode_dir.join("AGENTS.md")
}

/// Remove any legacy `<!-- COLGREP_START -->...<!-- COLGREP_END -->` block from `AGENTS.md`.
///
/// Older versions of `colgrep --install-opencode` appended the full `SKILL.md`
/// unconditionally to `AGENTS.md`. Now that hooks inject project-aware context
/// dynamically and `skills/colgrep/SKILL.md` provides progressive disclosure,
/// removing the legacy block avoids duplicating instructions on every project.
fn remove_legacy_agents_md_in(opencode_dir: &Path) -> Result<bool> {
    let agents_path = agents_md_path_in(opencode_dir);
    if !agents_path.exists() {
        return Ok(false);
    }

    let content = fs::read_to_string(&agents_path)?;
    if let (Some(start), Some(end)) = (
        content.find(COLGREP_MARKER_START),
        content.find(COLGREP_MARKER_END),
    ) {
        let end_pos = end + COLGREP_MARKER_END.len();
        let new_content = format!("{}{}", &content[..start], &content[end_pos..]);
        let cleaned = new_content.trim().to_string();

        if cleaned.is_empty() || cleaned == "# OpenCode Agent Tools" {
            fs::remove_file(&agents_path)?;
        } else {
            fs::write(&agents_path, format!("{cleaned}\n"))?;
        }
        return Ok(true);
    }

    Ok(false)
}

/// Install the OpenCode plugin hook + skill inside `opencode_dir`.
fn install_opencode_in(opencode_dir: &Path) -> Result<(PathBuf, PathBuf, bool)> {
    let plugin_path = plugin_path_in(opencode_dir);
    if let Some(parent) = plugin_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    fs::write(&plugin_path, OPENCODE_PLUGIN_JS)
        .with_context(|| format!("Failed to write {}", plugin_path.display()))?;

    let skill_dir = skill_dir_in(opencode_dir);
    fs::create_dir_all(&skill_dir)
        .with_context(|| format!("Failed to create {}", skill_dir.display()))?;
    let skill_path = skill_dir.join("SKILL.md");
    fs::write(&skill_path, super::standalone_skill_md(""))
        .with_context(|| format!("Failed to write {}", skill_path.display()))?;

    let cleaned_legacy = remove_legacy_agents_md_in(opencode_dir)?;
    Ok((plugin_path, skill_path, cleaned_legacy))
}

/// Remove the OpenCode plugin hook, skill, and any legacy `AGENTS.md` block from `opencode_dir`.
fn uninstall_opencode_in(opencode_dir: &Path) -> Result<bool> {
    let mut removed_any = false;

    let plugin_path = plugin_path_in(opencode_dir);
    if plugin_path.exists() {
        fs::remove_file(&plugin_path)
            .with_context(|| format!("Failed to remove {}", plugin_path.display()))?;
        removed_any = true;
    }

    let skill_dir = skill_dir_in(opencode_dir);
    let skill_path = skill_dir.join("SKILL.md");
    if skill_path.exists() {
        fs::remove_file(&skill_path)
            .with_context(|| format!("Failed to remove {}", skill_path.display()))?;
        removed_any = true;
    }
    if skill_dir.exists() {
        let is_empty = fs::read_dir(&skill_dir)
            .map(|mut rd| rd.next().is_none())
            .unwrap_or(false);
        if is_empty {
            let _ = fs::remove_dir(&skill_dir);
        }
    }

    if remove_legacy_agents_md_in(opencode_dir)? {
        removed_any = true;
    }

    Ok(removed_any)
}

/// Install colgrep (plugin hooks + skill) for OpenCode.
pub fn install_opencode() -> Result<()> {
    println!("Installing colgrep for OpenCode...");

    let opencode_dir = get_opencode_dir()?;
    let (plugin_path, skill_path, cleaned_legacy) = install_opencode_in(&opencode_dir)?;

    println!(
        "{} Installed OpenCode plugin hook at {}",
        "✓".green(),
        plugin_path.display()
    );
    println!(
        "{} Installed OpenCode skill at {}",
        "✓".green(),
        skill_path.display()
    );
    if cleaned_legacy {
        println!(
            "{} Removed legacy colgrep block from {}",
            "✓".green(),
            agents_md_path_in(&opencode_dir).display()
        );
    }

    print_opencode_success();
    Ok(())
}

/// Uninstall colgrep from OpenCode.
pub fn uninstall_opencode() -> Result<()> {
    println!("Uninstalling colgrep from OpenCode...");

    let opencode_dir = get_opencode_dir()?;
    if uninstall_opencode_in(&opencode_dir)? {
        println!(
            "{} Removed colgrep plugin and skill from {}",
            "✓".green(),
            opencode_dir.display()
        );
    } else {
        println!(
            "  {} OpenCode integration not installed in {}",
            "-".dimmed(),
            opencode_dir.display()
        );
    }

    println!();
    println!("{}", "Colgrep has been uninstalled from OpenCode.".green());
    Ok(())
}

fn print_opencode_success() {
    println!();
    println!("{}", "═".repeat(70).cyan());
    println!();
    println!(
        "  {} {}",
        "✓".green().bold(),
        "COLGREP INSTALLED FOR OPENCODE".green().bold()
    );
    println!();
    println!(
        "  {}",
        "Colgrep is now installed with plugin hooks + skill for OpenCode.".white()
    );
    println!();
    println!("  {}", "Usage in OpenCode:".cyan().bold());
    println!(
        "    {}",
        "Restart OpenCode and search your codebase in natural language.".white()
    );
    println!("    {}", "Example: \"find error handling logic\"".white());
    println!();
    println!("  {}", "To uninstall:".cyan().bold());
    println!("    {}", "colgrep --uninstall-opencode".green());
    println!();
    println!("{}", "═".repeat(70).cyan());
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn install_writes_plugin_and_skill_and_cleans_legacy_agents_md() {
        let tmp = TempDir::new().unwrap();
        let agents_path = agents_md_path_in(tmp.path());
        fs::write(
            &agents_path,
            format!(
                "# Custom Notes\n\n{COLGREP_MARKER_START}\nlegacy block\n{COLGREP_MARKER_END}\n"
            ),
        )
        .unwrap();

        let (plugin_path, skill_path, cleaned_legacy) = install_opencode_in(tmp.path()).unwrap();
        assert!(cleaned_legacy);
        assert!(plugin_path.exists());
        assert!(skill_path.exists());

        let plugin = fs::read_to_string(&plugin_path).unwrap();
        assert!(plugin.contains("experimental.chat.system.transform"));
        assert!(plugin.contains("experimental.session.compacting"));
        assert!(plugin.contains("tool.execute.before"));
        assert!(plugin.contains("--session-hook"));

        let skill = fs::read_to_string(&skill_path).unwrap();
        assert!(skill.starts_with("---\nname: colgrep\n"));

        // Non-colgrep user content in AGENTS.md is preserved.
        let agents = fs::read_to_string(&agents_path).unwrap();
        assert_eq!(agents.trim(), "# Custom Notes");
    }

    #[test]
    fn uninstall_removes_plugin_skill_and_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        install_opencode_in(tmp.path()).unwrap();

        assert!(uninstall_opencode_in(tmp.path()).unwrap());
        assert!(!plugin_path_in(tmp.path()).exists());
        assert!(!skill_dir_in(tmp.path()).exists());
        assert!(!uninstall_opencode_in(tmp.path()).unwrap());
    }
}
