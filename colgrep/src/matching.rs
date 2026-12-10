//! Line-level pattern matching over a code unit or a file.
//!
//! `PatternMatcher` compiles the effective pattern once; the scanners report which
//! lines of a unit's code, or of a file on disk, contain a match. [`line_matcher`]
//! is the single place that picks the effective matcher from the CLI flags, and
//! [`annotate`] is the single writer of [`colgrep::SearchResult::lines`] so the
//! verbose renderer and `--json` cannot disagree about where a result matched.

use std::path::Path;

use colgrep::{bre_to_ere, escape_literal_braces};

/// Pre-compiled pattern matcher for efficient repeated matching.
/// Compiling regex is expensive (~microseconds), so we do it once and reuse.
///
/// Backed by `fancy-regex` so lookaround (`(?=...)`, `(?<=...)`) and
/// backreferences (`\1`) work. Standard patterns still go through the
/// fast `regex`-crate engine internally; the fancy backtracking NFA only
/// kicks in for features `regex` cannot handle.
pub(crate) struct PatternMatcher {
    kind: PatternKind,
    case_sensitive: bool,
}

pub(crate) enum PatternKind {
    /// Compiled regex (case-insensitivity is baked into the pattern via
    /// an inline `(?i)` flag — `case_sensitive` is informational here).
    Regex(fancy_regex::Regex),
    /// Pre-normalized literal needle. When `case_sensitive` is false this
    /// has been lowercased and lines are lowercased before `.contains`.
    Literal(String),
}

impl PatternMatcher {
    /// Create a new pattern matcher based on the matching mode.
    /// - `extended_regexp`: Use ERE (extended regular expressions)
    /// - `fixed_strings`: Treat pattern as literal (overrides extended_regexp)
    /// - `word_regexp`: Add word boundaries
    /// - `case_sensitive`: When false, prefixes `(?i)` so matching is
    ///   case-insensitive (colgrep's historical default).
    pub(crate) fn new(
        pattern: &str,
        extended_regexp: bool,
        fixed_strings: bool,
        word_regexp: bool,
        case_sensitive: bool,
    ) -> Self {
        let effective_use_regex = extended_regexp && !fixed_strings;
        let case_prefix = if case_sensitive { "" } else { "(?i)" };
        let literal_needle = || {
            if case_sensitive {
                pattern.to_string()
            } else {
                pattern.to_lowercase()
            }
        };

        if effective_use_regex {
            let ere_pattern = escape_literal_braces(&bre_to_ere(pattern));
            let body = if word_regexp {
                format!(r"\b{}\b", ere_pattern)
            } else {
                ere_pattern
            };
            let regex_pattern = format!("{}{}", case_prefix, body);
            match fancy_regex::Regex::new(&regex_pattern) {
                Ok(re) => PatternMatcher {
                    kind: PatternKind::Regex(re),
                    case_sensitive,
                },
                Err(_) => PatternMatcher {
                    kind: PatternKind::Literal(literal_needle()),
                    case_sensitive,
                },
            }
        } else if word_regexp {
            let escaped = regex::escape(pattern);
            let regex_pattern = format!(r"{}\b{}\b", case_prefix, escaped);
            match fancy_regex::Regex::new(&regex_pattern) {
                Ok(re) => PatternMatcher {
                    kind: PatternKind::Regex(re),
                    case_sensitive,
                },
                Err(_) => PatternMatcher {
                    kind: PatternKind::Literal(literal_needle()),
                    case_sensitive,
                },
            }
        } else {
            PatternMatcher {
                kind: PatternKind::Literal(literal_needle()),
                case_sensitive,
            }
        }
    }

    /// Test whether a single line matches.
    pub(crate) fn line_matches(&self, line: &str) -> bool {
        match &self.kind {
            // `is_match` is `Result<bool>` under fancy-regex (the backtracking
            // engine can fail with `backtrack_limit_exceeded` on adversarial
            // patterns). Treat any such failure as "no match" so a single
            // pathological line cannot abort the whole scan.
            PatternKind::Regex(re) => re.is_match(line).unwrap_or(false),
            PatternKind::Literal(needle) => {
                if self.case_sensitive {
                    line.contains(needle.as_str())
                } else {
                    line.to_lowercase().contains(needle)
                }
            }
        }
    }

    /// Find matching line numbers within a code unit's content.
    /// Returns 1-indexed line numbers where matches were found.
    pub(crate) fn find_matches_in_unit(&self, unit: &colgrep::CodeUnit) -> Vec<usize> {
        let matches: Vec<usize> = unit
            .code
            .lines()
            .enumerate()
            .filter_map(|(i, line)| {
                if self.line_matches(line) {
                    Some(unit.line + i)
                } else {
                    None
                }
            })
            .collect();

        if matches.is_empty() {
            if let PatternKind::Regex(_) = &self.kind {
                return self.literal_fallback(unit);
            }
        }
        matches
    }

    /// Literal fallback for when regex mode produces no matches.
    pub(crate) fn literal_fallback(&self, unit: &colgrep::CodeUnit) -> Vec<usize> {
        let pattern_str = match &self.kind {
            PatternKind::Regex(re) => re.as_str().to_string(),
            PatternKind::Literal(p) => p.clone(),
        };
        let needle = if self.case_sensitive {
            pattern_str
        } else {
            pattern_str.to_lowercase()
        };

        unit.code
            .lines()
            .enumerate()
            .filter_map(|(i, line)| {
                let haystack = if self.case_sensitive {
                    line.to_string()
                } else {
                    line.to_lowercase()
                };
                if haystack.contains(&needle) {
                    Some(unit.line + i)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Scan a file from disk for matching lines. Used by compact regex mode
    /// so we don't miss matches in chunks that were merged into a leader
    /// by `collapse_by_file` (the leader's `unit.code` only carries one
    /// chunk's text). Returns 1-indexed `(line_number, line_content)`
    /// pairs in source order.
    pub(crate) fn find_matches_in_file(&self, file: &Path) -> Vec<(usize, String)> {
        let content = match std::fs::read_to_string(file) {
            Ok(c) => c,
            Err(_) => return Vec::new(),
        };

        let matches: Vec<(usize, String)> = content
            .lines()
            .enumerate()
            .filter_map(|(i, line)| {
                if self.line_matches(line) {
                    Some((i + 1, line.to_string()))
                } else {
                    None
                }
            })
            .collect();

        if !matches.is_empty() {
            return matches;
        }

        // Literal fallback when the regex (often regex metacharacters
        // a user meant literally) finds nothing.
        if let PatternKind::Regex(re) = &self.kind {
            let needle_raw = re.as_str();
            let needle = if self.case_sensitive {
                needle_raw.to_string()
            } else {
                needle_raw.to_lowercase()
            };
            return content
                .lines()
                .enumerate()
                .filter_map(|(i, line)| {
                    let haystack = if self.case_sensitive {
                        line.to_string()
                    } else {
                        line.to_lowercase()
                    };
                    if haystack.contains(&needle) {
                        Some((i + 1, line.to_string()))
                    } else {
                        None
                    }
                })
                .collect();
        }

        matches
    }
}

/// The effective line matcher for a search: the `-e` pattern with its own flags when
/// one was given, otherwise the query as a literal with `case_sensitive` deciding
/// case folding. This is the selection the renderer has always made inline.
pub(crate) fn line_matcher(
    query: &str,
    text_pattern: Option<&str>,
    extended_regexp: bool,
    fixed_strings: bool,
    word_regexp: bool,
    case_sensitive: bool,
) -> PatternMatcher {
    match text_pattern {
        Some(p) => PatternMatcher::new(
            p,
            extended_regexp,
            fixed_strings,
            word_regexp,
            case_sensitive,
        ),
        None => PatternMatcher::new(query, false, true, false, case_sensitive),
    }
}

/// Fill every result's `lines` from `matcher`, once, after the result cut.
///
/// The unit's code is already in memory, so this costs no I/O; results with no
/// literal match (a purely semantic hit) keep an empty list.
pub(crate) fn annotate(results: &mut [colgrep::SearchResult], matcher: &PatternMatcher) {
    for result in results {
        result.lines = matcher.find_matches_in_unit(&result.unit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(file: &str, line: usize, end_line: usize, code: &str) -> colgrep::CodeUnit {
        let mut u = colgrep::CodeUnit::new(
            "u".to_string(),
            std::path::PathBuf::from(file),
            line,
            end_line,
            colgrep::Language::Markdown,
            colgrep::UnitType::Document,
            None,
        );
        u.code = code.to_string();
        u
    }

    /// `-e` wins over the query when both are present: the annotation must use
    /// the same matcher the text renderer always used.
    #[test]
    fn line_matcher_prefers_the_pattern() {
        let matcher = line_matcher("query words", Some("NEEDLE"), false, false, false, false);
        let u = unit("note.md", 10, 12, "NEEDLE here\nquery words\n");
        assert_eq!(matcher.find_matches_in_unit(&u), vec![10]);
    }

    /// The compact `-e` path scans the file, so it still reports matches outside
    /// the leader's code; the unit scan does not.
    #[test]
    fn compact_pattern_mode_matches_a_file_scan() {
        let dir = std::env::temp_dir().join("colgrep_matching_scan_test");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("note.md");
        std::fs::write(&file, "alpha\nbeta\nNEEDLE here\n").unwrap();

        let matcher = PatternMatcher::new("NEEDLE", false, true, false, false);
        let file_hits = matcher.find_matches_in_file(&file);
        assert_eq!(file_hits.len(), 1);
        assert_eq!(file_hits[0].0, 3);

        let leader = unit("note.md", 1, 1, "alpha");
        assert!(matcher.find_matches_in_unit(&leader).is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }
}
