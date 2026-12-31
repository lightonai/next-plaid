use anyhow::{Context, Result};
use colored::Colorize;
use std::fs;
use std::path::{Path, PathBuf};

/// Antigravity plugin manifest (`plugin.json`).
const ANTIGRAVITY_PLUGIN_JSON: &str = r#"{
  "name": "colgrep",
  "author": "LightOn AI",
  "homepage": "https://github.com/lightonai/next-plaid",
  "repository": "https://github.com/lightonai/next-plaid"
}
"#;

/// Antigravity lifecycle hooks (`hooks.json`, placed at the plugin root).
///
/// Uses Antigravity's native hook schema:
/// - `SessionStart` (flat handler list): injects colgrep instructions into the
///   session when the workspace is indexed or small enough to index on first use.
/// - `PreToolUse` on `invoke_subagent` (grouped matcher/hooks): propagates
///   colgrep instructions into spawned subagent prompts via `overwrite`.
const ANTIGRAVITY_HOOKS_JSON: &str = r#"{
  "colgrep": {
    "SessionStart": [
      {
        "type": "command",
        "command": "colgrep --antigravity-session-hook",
        "timeout": 10
      }
    ],
    "PreToolUse": [
      {
        "matcher": "invoke_subagent",
        "hooks": [
          {
            "type": "command",
            "command": "colgrep --antigravity-subagent-hook",
            "timeout": 10
          }
        ]
      }
    ]
  }
}
"#;

/// Get the Antigravity global configuration directory.
///
/// Honors `ANTIGRAVITY_CONFIG_DIR` when set to a non-empty value, otherwise
/// defaults to `~/.gemini/config`.
fn get_antigravity_config_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("ANTIGRAVITY_CONFIG_DIR") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    let home = dirs::home_dir().context("Could not determine home directory")?;
    Ok(home.join(".gemini").join("config"))
}

/// Get the colgrep plugin directory inside an Antigravity config root.
fn plugin_dir_in(config_dir: &Path) -> PathBuf {
    config_dir.join("plugins").join("colgrep")
}

/// Install the colgrep Antigravity plugin inside `config_dir`.
fn install_antigravity_in(config_dir: &Path) -> Result<PathBuf> {
    let plugin_dir = plugin_dir_in(config_dir);
    let skill_dir = plugin_dir.join("skills").join("colgrep");
    fs::create_dir_all(&skill_dir)
        .with_context(|| format!("Failed to create {}", skill_dir.display()))?;

    fs::write(plugin_dir.join("plugin.json"), ANTIGRAVITY_PLUGIN_JSON)
        .with_context(|| format!("Failed to write {}/plugin.json", plugin_dir.display()))?;
    fs::write(plugin_dir.join("hooks.json"), ANTIGRAVITY_HOOKS_JSON)
        .with_context(|| format!("Failed to write {}/hooks.json", plugin_dir.display()))?;
    fs::write(skill_dir.join("SKILL.md"), super::standalone_skill_md(""))
        .with_context(|| format!("Failed to write {}/SKILL.md", skill_dir.display()))?;

    Ok(plugin_dir)
}

/// Remove the colgrep Antigravity plugin from `config_dir`.
/// Returns `Ok(true)` if the plugin directory existed and was removed.
fn uninstall_antigravity_in(config_dir: &Path) -> Result<bool> {
    let plugin_dir = plugin_dir_in(config_dir);
    if !plugin_dir.exists() {
        return Ok(false);
    }
    fs::remove_dir_all(&plugin_dir)
        .with_context(|| format!("Failed to remove {}", plugin_dir.display()))?;
    Ok(true)
}

/// Install colgrep as a plugin (skill + lifecycle hooks) for Antigravity.
pub fn install_antigravity() -> Result<()> {
    println!("Installing colgrep for Antigravity...");

    let config_dir = get_antigravity_config_dir()?;
    let plugin_dir = install_antigravity_in(&config_dir)?;

    println!(
        "{} Installed Antigravity plugin at {}",
        "✓".green(),
        plugin_dir.display()
    );
    println!("  {} {}/plugin.json", "-".dimmed(), plugin_dir.display());
    println!("  {} {}/hooks.json", "-".dimmed(), plugin_dir.display());
    println!(
        "  {} {}/skills/colgrep/SKILL.md",
        "-".dimmed(),
        plugin_dir.display()
    );

    print_antigravity_success();
    Ok(())
}

/// Uninstall colgrep plugin from Antigravity.
pub fn uninstall_antigravity() -> Result<()> {
    println!("Uninstalling colgrep from Antigravity...");

    let config_dir = get_antigravity_config_dir()?;
    if uninstall_antigravity_in(&config_dir)? {
        println!(
            "{} Removed colgrep plugin from {}",
            "✓".green(),
            plugin_dir_in(&config_dir).display()
        );
    } else {
        println!(
            "  {} Antigravity plugin not installed at {}",
            "-".dimmed(),
            plugin_dir_in(&config_dir).display()
        );
    }

    println!();
    println!(
        "{}",
        "Colgrep has been uninstalled from Antigravity.".green()
    );
    Ok(())
}

fn print_antigravity_success() {
    println!();
    println!("{}", "═".repeat(70).cyan());
    println!();
    println!(
        "  {} {}",
        "✓".green().bold(),
        "COLGREP INSTALLED FOR ANTIGRAVITY".green().bold()
    );
    println!();
    println!(
        "  {}",
        "Colgrep is now installed with skill + SessionStart/PreToolUse hooks.".white()
    );
    println!();
    println!("  {}", "Usage in Antigravity:".cyan().bold());
    println!(
        "    {}",
        "Start a new Antigravity session and search your codebase naturally.".white()
    );
    println!("    {}", "Example: \"find error handling logic\"".white());
    println!();
    println!("  {}", "To uninstall:".cyan().bold());
    println!("    {}", "colgrep --uninstall-antigravity".green());
    println!();
    println!("{}", "═".repeat(70).cyan());
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn install_writes_valid_plugin_hooks_and_skill() {
        let tmp = TempDir::new().unwrap();
        let plugin_dir = install_antigravity_in(tmp.path()).unwrap();

        assert_eq!(plugin_dir, tmp.path().join("plugins").join("colgrep"));

        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(plugin_dir.join("plugin.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["name"], "colgrep");

        let hooks: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(plugin_dir.join("hooks.json")).unwrap())
                .unwrap();
        // SessionStart is a flat array of command handlers
        let session_start = hooks["colgrep"]["SessionStart"].as_array().unwrap();
        assert_eq!(session_start.len(), 1);
        assert_eq!(session_start[0]["type"], "command");
        assert_eq!(
            session_start[0]["command"],
            "colgrep --antigravity-session-hook"
        );
        // PreToolUse is grouped by {matcher, hooks}
        let pre_tool = hooks["colgrep"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre_tool.len(), 1);
        assert_eq!(pre_tool[0]["matcher"], "invoke_subagent");
        assert_eq!(
            pre_tool[0]["hooks"][0]["command"],
            "colgrep --antigravity-subagent-hook"
        );

        let skill = fs::read_to_string(plugin_dir.join("skills/colgrep/SKILL.md")).unwrap();
        assert!(skill.starts_with("---\nname: colgrep\n"));
    }

    #[test]
    fn install_and_uninstall_are_idempotent() {
        let tmp = TempDir::new().unwrap();
        install_antigravity_in(tmp.path()).unwrap();
        install_antigravity_in(tmp.path()).unwrap();

        assert!(uninstall_antigravity_in(tmp.path()).unwrap());
        assert!(!plugin_dir_in(tmp.path()).exists());
        // Second uninstall is a clean no-op
        assert!(!uninstall_antigravity_in(tmp.path()).unwrap());
    }
}
