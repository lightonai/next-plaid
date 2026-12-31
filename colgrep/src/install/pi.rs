use anyhow::{Context, Result};
use colored::Colorize;
use std::fs;
use std::path::{Path, PathBuf};

/// Pi coding agent extension (`~/.pi/agent/extensions/colgrep.js`).
///
/// Uses zero external imports so it works across both `@earendil-works/pi-coding-agent`
/// and legacy `@mariozechner/pi-coding-agent` installs. Calls `colgrep --session-hook`
/// once per workspace directory (respecting `--hook-mode`, `--agent`, and the
/// indexed/small-project guard) and injects instructions via `before_agent_start`.
const PI_EXTENSION_JS: &str = r#"// Managed by `colgrep --install-pi`. Remove with `colgrep --uninstall-pi`.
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

export default function (pi) {
  const cache = new Map();

  function getContext(cwd) {
    const key = cwd || process.cwd();
    if (!cache.has(key)) {
      cache.set(key, loadColgrepContext(key));
    }
    return cache.get(key);
  }

  pi.on("before_agent_start", async (event, ctx) => {
    const context = getContext(ctx?.cwd);
    if (!context) return;

    // Modern Pi: mutate systemPromptOptions in place so later extensions and
    // active tool lists are not overridden by forceSystemPrompt.
    if (event?.systemPromptOptions && typeof event.systemPromptOptions === "object") {
      const existing = event.systemPromptOptions.appendSystemPrompt;
      if (typeof existing === "string" && existing.includes(context)) {
        return;
      }
      event.systemPromptOptions.appendSystemPrompt = existing
        ? `${existing}\n\n${context}`
        : context;
      return;
    }

    // Older Pi fallback: return an updated systemPrompt string.
    if (typeof event?.systemPrompt === "string") {
      if (event.systemPrompt.includes(context)) {
        return;
      }
      return {
        systemPrompt: `${event.systemPrompt}\n\n${context}`,
      };
    }
  });
}
"#;

/// Get the Pi coding agent data directory (`$PI_CODING_AGENT_DIR` or `~/.pi/agent`).
fn get_pi_agent_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("PI_CODING_AGENT_DIR") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    let home = dirs::home_dir().context("Could not determine home directory")?;
    Ok(home.join(".pi").join("agent"))
}

fn extension_path_in(pi_dir: &Path) -> PathBuf {
    pi_dir.join("extensions").join("colgrep.js")
}

fn skill_dir_in(pi_dir: &Path) -> PathBuf {
    pi_dir.join("skills").join("colgrep")
}

/// Install the Pi extension hook + skill inside `pi_dir`.
fn install_pi_in(pi_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let ext_path = extension_path_in(pi_dir);
    if let Some(parent) = ext_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    fs::write(&ext_path, PI_EXTENSION_JS)
        .with_context(|| format!("Failed to write {}", ext_path.display()))?;

    let skill_dir = skill_dir_in(pi_dir);
    fs::create_dir_all(&skill_dir)
        .with_context(|| format!("Failed to create {}", skill_dir.display()))?;
    let skill_path = skill_dir.join("SKILL.md");
    fs::write(&skill_path, super::standalone_skill_md(""))
        .with_context(|| format!("Failed to write {}", skill_path.display()))?;

    Ok((ext_path, skill_path))
}

/// Remove the Pi extension hook + skill from `pi_dir`.
fn uninstall_pi_in(pi_dir: &Path) -> Result<bool> {
    let mut removed_any = false;

    let ext_path = extension_path_in(pi_dir);
    if ext_path.exists() {
        fs::remove_file(&ext_path)
            .with_context(|| format!("Failed to remove {}", ext_path.display()))?;
        removed_any = true;
    }

    let skill_dir = skill_dir_in(pi_dir);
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

    Ok(removed_any)
}

/// Install colgrep (extension hook + skill) for Pi coding agent.
pub fn install_pi() -> Result<()> {
    println!("Installing colgrep for Pi...");

    let pi_dir = get_pi_agent_dir()?;
    let (ext_path, skill_path) = install_pi_in(&pi_dir)?;

    println!(
        "{} Installed Pi extension hook at {}",
        "✓".green(),
        ext_path.display()
    );
    println!(
        "{} Installed Pi skill at {}",
        "✓".green(),
        skill_path.display()
    );

    print_pi_success();
    Ok(())
}

/// Uninstall colgrep from Pi coding agent.
pub fn uninstall_pi() -> Result<()> {
    println!("Uninstalling colgrep from Pi...");

    let pi_dir = get_pi_agent_dir()?;
    if uninstall_pi_in(&pi_dir)? {
        println!(
            "{} Removed colgrep extension and skill from {}",
            "✓".green(),
            pi_dir.display()
        );
    } else {
        println!(
            "  {} Pi integration not installed in {}",
            "-".dimmed(),
            pi_dir.display()
        );
    }

    println!();
    println!("{}", "Colgrep has been uninstalled from Pi.".green());
    Ok(())
}

fn print_pi_success() {
    println!();
    println!("{}", "═".repeat(70).cyan());
    println!();
    println!(
        "  {} {}",
        "✓".green().bold(),
        "COLGREP INSTALLED FOR PI".green().bold()
    );
    println!();
    println!(
        "  {}",
        "Colgrep is now installed with extension hooks + skill for Pi.".white()
    );
    println!();
    println!("  {}", "Usage in Pi:".cyan().bold());
    println!(
        "    {}",
        "Start a new session (or run /reload) and search your codebase naturally.".white()
    );
    println!("    {}", "Example: \"find error handling logic\"".white());
    println!();
    println!("  {}", "To uninstall:".cyan().bold());
    println!("    {}", "colgrep --uninstall-pi".green());
    println!();
    println!("{}", "═".repeat(70).cyan());
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn install_writes_extension_and_skill() {
        let tmp = TempDir::new().unwrap();
        let (ext_path, skill_path) = install_pi_in(tmp.path()).unwrap();

        assert_eq!(ext_path, tmp.path().join("extensions").join("colgrep.js"));
        assert_eq!(
            skill_path,
            tmp.path().join("skills").join("colgrep").join("SKILL.md")
        );

        let ext = fs::read_to_string(&ext_path).unwrap();
        assert!(ext.contains("before_agent_start"));
        assert!(ext.contains("systemPromptOptions"));
        assert!(ext.contains("--session-hook"));

        let skill = fs::read_to_string(&skill_path).unwrap();
        assert!(skill.starts_with("---\nname: colgrep\n"));
    }

    #[test]
    fn install_and_uninstall_are_idempotent() {
        let tmp = TempDir::new().unwrap();
        install_pi_in(tmp.path()).unwrap();
        install_pi_in(tmp.path()).unwrap();

        assert!(uninstall_pi_in(tmp.path()).unwrap());
        assert!(!extension_path_in(tmp.path()).exists());
        assert!(!skill_dir_in(tmp.path()).exists());
        assert!(!uninstall_pi_in(tmp.path()).unwrap());
    }
}
