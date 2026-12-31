use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Fixture {
    _temp: tempfile::TempDir,
    root: PathBuf,
    config: PathBuf,
    index: PathBuf,
    cache: PathBuf,
    model: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("project");
        fs::create_dir_all(root.join("node_modules")).unwrap();
        let git = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&root)
            .output()
            .unwrap();
        assert!(git.status.success());
        fs::write(root.join(".gitignore"), "ignored.py\n").unwrap();
        for path in [
            "eligible.py",
            "ignored.py",
            "config_ignored.py",
            "node_modules/dependency.py",
        ] {
            fs::write(root.join(path), "print(1)\n").unwrap();
        }
        fs::write(root.join("notes.md"), "# Notes\n").unwrap();
        let config = base.join("config");
        fs::create_dir_all(config.join("colgrep")).unwrap();
        fs::write(
            config.join("colgrep/config.json"),
            r#"{"extra_ignore":["config_ignored.py"]}"#,
        )
        .unwrap();
        Self {
            _temp: temp,
            root,
            config,
            index: base.join("index"),
            cache: base.join("cache"),
            model: base.join("nonexistent-model"),
        }
    }

    fn preview(&self, path: &Path) -> Output {
        let out = Command::new(env!("CARGO_BIN_EXE_colgrep"))
            .args(["init", "--force-cpu", "--dry-run", "--model"])
            .arg(&self.model)
            .arg(path)
            .current_dir(&self.root)
            .env("XDG_CONFIG_HOME", &self.config)
            .env("XDG_CACHE_HOME", &self.cache)
            .env("COLGREP_DATA_DIR", &self.index)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    fn assert_config_unchanged(&self) {
        assert_eq!(
            fs::read_to_string(self.config.join("colgrep/config.json")).unwrap(),
            r#"{"extra_ignore":["config_ignored.py"]}"#
        );
        assert!(!self.cache.join("colgrep").exists());
    }
}

fn lines(output: &Output) -> Vec<String> {
    String::from_utf8(output.stdout.clone())
        .unwrap()
        .lines()
        .map(|line| line.replace('\\', "/"))
        .collect()
}

#[test]
fn init_dry_run_uses_scan_rules_without_model_or_index() {
    let f = Fixture::new();
    let out = f.preview(&f.root);
    assert_eq!(lines(&out), ["eligible.py", "notes.md"]);
    f.assert_config_unchanged();
    assert!(!f.index.exists());
}

#[test]
fn init_dry_run_previews_parent_registration_without_persisting() {
    let f = Fixture::new();
    fs::write(f.root.join(".gitignore"), "ignored.py\ncorpus/\n").unwrap();
    fs::create_dir_all(f.root.join("corpus/private")).unwrap();
    fs::write(f.root.join("corpus/.gitignore"), "private/\n").unwrap();
    fs::write(f.root.join("corpus/keep.md"), "# Keep\n").unwrap();
    fs::write(f.root.join("corpus/private/no.md"), "# Skip\n").unwrap();
    let parent = f.index.join("parent");
    fs::create_dir_all(&parent).unwrap();
    let metadata = serde_json::json!({
        "project_path": f.root,
        "project_name": "project",
        "model": f.model,
    })
    .to_string();
    fs::write(parent.join("project.json"), &metadata).unwrap();

    let out = f.preview(&f.root.join("corpus"));
    assert_eq!(lines(&out), ["corpus/keep.md", "eligible.py", "notes.md"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("would register corpus"));
    f.assert_config_unchanged();
    assert_eq!(
        fs::read_to_string(parent.join("project.json")).unwrap(),
        metadata
    );
    assert_eq!(fs::read_dir(&parent).unwrap().count(), 1);
    assert_eq!(fs::read_dir(&f.index).unwrap().count(), 1);
}
