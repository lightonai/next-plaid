//! Tests for Markdown extraction (text-based, section units).

use super::common::*;
use crate::embed::build_embedding_text;
use crate::parser::{Language, UnitType};

const NOTE: &str = r#"---
title: Retrieval notes
tags: [search, colbert]
---

Preamble about late interaction.

# Retrieval
Intro line.

## Scoring
MaxSim sums the best match per query token.

```python
# not a heading
score = maxsim(q, d)
```

### Tables
| model | dim |
|-------|-----|
| colbert | 128 |
| plaid | 128 |

## Indexing
Each document becomes one unit.
#tag is not a heading
"#;

#[test]
fn test_section_embedding_text() {
    let units = assert_extractor_invariants(NOTE, Language::Markdown, "note.md");
    let scoring = get_unit_by_name(&units, "Scoring").unwrap();
    assert_eq!(scoring.unit_type, UnitType::Section);
    let expected = r#"Section: Scoring
Signature: ## Scoring
Class: Retrieval
File: note note.md
Code:
## Scoring
MaxSim sums the best match per query token.

```python
# not a heading
score = maxsim(q, d)
```"#;
    assert_eq!(build_embedding_text(scoring), expected);
}

#[test]
fn test_subsection_has_parent_heading() {
    let units = assert_extractor_invariants(NOTE, Language::Markdown, "note.md");
    let tables = get_unit_by_name(&units, "Tables").unwrap();
    assert_eq!(tables.parent_class.as_deref(), Some("Scoring"));
    assert_eq!((tables.line, tables.end_line), (19, 23));
    let scoring = get_unit_by_name(&units, "Scoring").unwrap();
    assert_eq!(scoring.parent_class.as_deref(), Some("Retrieval"));
    assert_eq!((scoring.line, scoring.end_line), (11, 17));
    // A heading pops everything at its own level or deeper.
    let indexing = get_unit_by_name(&units, "Indexing").unwrap();
    assert_eq!(indexing.parent_class.as_deref(), Some("Retrieval"));
    assert_eq!((indexing.line, indexing.end_line), (25, 27));
    let retrieval = get_unit_by_name(&units, "Retrieval").unwrap();
    assert_eq!(retrieval.parent_class, None);
    assert_eq!((retrieval.line, retrieval.end_line), (8, 9));
}

#[test]
fn test_preamble_is_named_after_file() {
    let units = assert_extractor_invariants(NOTE, Language::Markdown, "note.md");
    let preamble = get_unit_by_name(&units, "note").unwrap();
    assert_eq!(preamble.parent_class, None);
    assert_eq!((preamble.line, preamble.end_line), (1, 6));
    assert!(preamble.code.contains("tags: [search, colbert]"));
    assert!(preamble.code.contains("Preamble about late interaction."));

    // No heading at all: the whole file is one unit named after it.
    let plain =
        assert_extractor_invariants("Just text.\n\nMore text.\n", Language::Markdown, "plain.md");
    assert_eq!(plain.len(), 1);
    assert_eq!(plain[0].name, "plain");
    assert_eq!((plain[0].line, plain[0].end_line), (1, 3));
}

#[test]
fn test_hash_that_is_not_a_heading() {
    // Front matter keys, a `#` inside a fence and `#tag` open nothing.
    let units = assert_extractor_invariants(NOTE, Language::Markdown, "note.md");
    let names: Vec<&str> = units.iter().map(|u| u.name.as_str()).collect();
    assert_eq!(
        names,
        ["note", "Retrieval", "Scoring", "Tables", "Indexing"]
    );

    // Four spaces make it indented code.
    let indented = assert_extractor_invariants("# A\n    # x\n", Language::Markdown, "a.md");
    assert_eq!(indented.len(), 1);
    assert_eq!(indented[0].name, "A");
}

#[test]
fn test_setext_headings() {
    let source = r#"Title
=====
Intro text.

Sub
---
Body.

---

After the rule.

Other
=====
Last.
"#;
    let units = assert_extractor_invariants(source, Language::Markdown, "setext.md");
    assert_eq!(units.len(), 3);
    let title = get_unit_by_name(&units, "Title").unwrap();
    assert_eq!((title.line, title.end_line), (1, 3));
    assert_eq!(title.parent_class, None);
    // `---` under `Sub` opens level 2; the `---` after a blank line does not.
    let sub = get_unit_by_name(&units, "Sub").unwrap();
    assert_eq!((sub.line, sub.end_line), (5, 11));
    assert_eq!(sub.parent_class.as_deref(), Some("Title"));
    assert_eq!(sub.signature, "Sub");
    let other = get_unit_by_name(&units, "Other").unwrap();
    assert_eq!((other.line, other.end_line), (13, 15));
    assert_eq!(other.parent_class, None);
}

#[test]
fn test_long_section_is_chunked_at_paragraphs() {
    let mut source = String::from("# Long\n");
    for p in 0..40 {
        source.push_str(&format!(
            "Paragraph {p} line one.\nParagraph {p} line two.\n\n"
        ));
    }
    source.push_str(&format!("# Wide\nShort.\n\n{}\n", "w".repeat(5000)));
    let units = assert_extractor_invariants(&source, Language::Markdown, "long.md");
    let chunks: Vec<_> = units.iter().filter(|u| u.name == "Long").collect();
    assert!(chunks.len() >= 2, "expected several chunks");
    for c in &chunks {
        assert!(c.end_line + 1 - c.line <= 60, "chunk too long");
        assert!(c.code.len() <= 4000, "chunk too big");
        // Cut at a paragraph break: never ends mid-paragraph.
        assert!(c.code.ends_with("line two."), "{:?}", c.code);
    }

    // A single line over the cap is kept whole, alone in its unit.
    let over: Vec<_> = units.iter().filter(|u| u.code.len() > 4000).collect();
    assert_eq!(over.len(), 1);
    assert_eq!(over[0].line, over[0].end_line);
}

#[test]
fn test_blocks_that_fit_are_never_cut() {
    // Prose with no blank line, then a block that fits a chunk on its own but
    // not after the prose: a plain cut at the line cap would fall inside it.
    let prose: String = (0..45).map(|n| format!("Prose line {n}.\n")).collect();
    let mut source = format!("# Table\n{prose}| id | value |\n|----|-------|\n");
    for r in 0..18 {
        source.push_str(&format!("| {r} | v{r} |\n"));
    }
    // A blank line inside the fence is where a paragraph cut would land.
    source.push_str(&format!("# Fence\n{prose}```text\n"));
    for n in 0..8 {
        source.push_str(&format!("first {n}\n"));
    }
    source.push('\n');
    for n in 0..8 {
        source.push_str(&format!("second {n}\n"));
    }
    source.push_str("```\n");

    let units = assert_extractor_invariants(&source, Language::Markdown, "blocks.md");
    for (first, last) in [("| id | value |", "| 17 | v17 |"), ("```text", "```")] {
        let unit = units.iter().find(|u| u.code.contains(first)).unwrap();
        assert!(unit.code.ends_with(last), "{first} was cut");
    }
}

#[test]
fn test_oversized_block_continuation_carries_its_header() {
    let mut source = String::from("# Tab\n| id | name |\n|----|------|\n");
    for r in 0..200 {
        source.push_str(&format!("| {r} | row-{r} |\n"));
    }
    source.push_str("# Fen\n```python\n");
    for n in 0..300 {
        match n % 11 {
            0 => source.push_str(&format!("# comment {n}\n")),
            5 => source.push('\n'),
            _ => source.push_str(&format!("x{n} = {n}\n")),
        }
    }
    source.push_str("```\n");

    let units = assert_extractor_invariants(&source, Language::Markdown, "big.md");
    let lines: Vec<&str> = source.lines().collect();
    // No `#` line inside the fence opens a section.
    assert!(units.iter().all(|u| u.name == "Tab" || u.name == "Fen"));
    for u in &units {
        assert!(u.end_line + 1 - u.line <= 60, "unit too long");
        assert!(u.code.len() <= 4000, "unit too big");
    }
    for (name, header) in [("Tab", "| id | name |"), ("Fen", "```python")] {
        let pieces: Vec<_> = units.iter().filter(|u| u.name == name).collect();
        assert!(pieces.len() >= 3, "{name} was not cut");
        // The first piece shares the heading's chunk; the rest say what they continue.
        for u in &pieces[1..] {
            assert_eq!(u.signature, header);
            assert!(!u.code.starts_with(header));
            assert_eq!(u.code, lines[u.line - 1..u.end_line].join("\n"));
        }
    }
}

#[test]
fn test_empty_file() {
    assert!(parse("", Language::Markdown, "empty.md").is_empty());
    assert!(parse("\n\n", Language::Markdown, "empty.md").is_empty());
}
