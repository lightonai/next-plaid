//! Markdown (`.md`, `.markdown`, `.mdx`) extraction.
//!
//! A note is split by heading, so a hit points at the section that answers a
//! query instead of at a whole file the embedding model only reads the first
//! 2,048 tokens of. `tree-sitter-md` (0.5.4) would parse the full CommonMark
//! tree, but headings, fenced code blocks and YAML front matter are all the
//! structure needed here, and notebook markdown cells are already read
//! textually (`notebook.rs`), so markdown is scanned line by line instead:
//!
//! - every ATX (`## Title`) and setext (`Title` over `===` or `---`) heading
//!   opens a [`UnitType::Section`] named after its text, with the enclosing
//!   heading as its parent, so `### C` under `## B` under `# A` reads
//!   "Section: C, Class: B". Text before the first heading is named after the
//!   file;
//! - a line inside a fenced block (```` ``` ```` or `~~~`, closed by the same
//!   character at the same or a greater length, or by the end of the file),
//!   YAML front matter (a `---` line at the top, followed by a non-blank line
//!   as in Pandoc, and closed by `---` or `...`; it stays in the first unit)
//!   and a `#tag` without a space never open a section. Neither does an empty
//!   `#` heading or a `|` table row. A fence may open after block quote
//!   markers and one list marker (`- ```sh`), and its closing line may be
//!   indented up to three columns past the opening marker. Such a fence ends
//!   with its quote (at a blank line, or a line with fewer `>` markers) or its
//!   list item (at a line indented less than the fence), as in CommonMark; a
//!   closer may leave out some `>` markers;
//! - a `---` line is a setext underline only under paragraph text: not under a
//!   blank line, a heading, a fence, a table row, a list item, a block quote,
//!   an indented code line or another rule, nor under a line that continues a
//!   list item or a block quote without a marker of its own.
//!
//! Long sections are cut into chunks at paragraph breaks so no unit grows past
//! what the embedding model reads. Fenced blocks and tables (two or more
//! consecutive `|` rows) are blocks the cut respects: a block that fits a
//! chunk is never cut, and a chunk that cannot take it closes before it. A
//! block larger than a chunk starts in the room left in the current chunk and
//! is cut between rows (between lines, preferably at a blank line, inside a
//! fence); every piece after the first takes the table's header row or the
//! fence's opening line as its signature, so a continuation still reads as
//! part of that table or code block. A piece is never only a fence's opening
//! line (unless the caps leave no room for its first content line), a table's
//! header and delimiter rows, or a fence's closing line: if the room left in
//! the current chunk is too small for that, the chunk closes before the block. Content right after such a block may join its last piece.
//! Blank lines at the edge of a chunk are left out, so units never overlap and
//! only blank lines lie between them.

use super::types::{CodeUnit, Language, UnitType};
use std::path::Path;

/// A section chunk is cut at a paragraph break once it reaches this many lines.
const MAX_UNIT_LINES: usize = 60;
/// ... or this many characters (prose is often one long line per paragraph).
const MAX_UNIT_CHARS: usize = 4000;

/// A heading and the 0-based line its section opens at (for a setext heading,
/// the text line above the underline).
struct Heading {
    line: usize,
    level: usize,
    title: String,
}

/// A fenced block or a run of table rows, as inclusive 0-based line numbers.
/// A `closed` fence ends with its closing line.
#[derive(Clone, Copy)]
struct Block {
    start: usize,
    end: usize,
    is_fence: bool,
    closed: bool,
}

/// An inclusive range of lines that becomes one unit. `header` is the first
/// line of the table or fence this chunk continues, if it does.
#[derive(Clone, Copy)]
struct Chunk {
    start: usize,
    end: usize,
    header: Option<usize>,
}

pub fn extract_markdown_units(path: &Path, source: &str) -> Vec<CodeUnit> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.iter().all(|l| l.trim().is_empty()) {
        return Vec::new();
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document")
        .to_string();

    // A byte order mark must not hide a heading on the first line.
    let mut scanned = lines.clone();
    scanned[0] = scanned[0].trim_start_matches('\u{feff}');
    let (headings, blocks) = scan(&scanned);
    let chunker = Chunker::new(&lines, &blocks);

    let mut units: Vec<CodeUnit> = Vec::new();
    // Heading stack of (level, title).
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut seg_start = 0usize;
    let mut seg_name = stem;
    let mut seg_parent: Option<String> = None;

    let flush =
        |units: &mut Vec<CodeUnit>, start: usize, end: usize, name: &str, parent: Option<&str>| {
            if end <= start {
                return;
            }
            for chunk in chunker.chunks(start, end - 1) {
                let mut unit = section_unit(path, name, parent, chunk.start, chunk.end, &lines);
                if let Some(header) = chunk.header {
                    unit.signature = lines[header].trim().to_string();
                }
                units.push(unit);
            }
        };

    for h in headings {
        flush(
            &mut units,
            seg_start,
            h.line,
            &seg_name,
            seg_parent.as_deref(),
        );
        while stack.last().is_some_and(|(lvl, _)| *lvl >= h.level) {
            stack.pop();
        }
        seg_parent = stack.last().map(|(_, t)| t.clone());
        seg_name = h.title.clone();
        stack.push((h.level, h.title));
        seg_start = h.line;
    }
    flush(
        &mut units,
        seg_start,
        lines.len(),
        &seg_name,
        seg_parent.as_deref(),
    );
    units
}

fn section_unit(
    path: &Path,
    name: &str,
    parent: Option<&str>,
    start: usize,
    end: usize,
    lines: &[&str],
) -> CodeUnit {
    let mut unit = CodeUnit::new(
        name.to_string(),
        path.to_path_buf(),
        start + 1,
        end + 1,
        Language::Markdown,
        UnitType::Section,
        parent,
    );
    unit.signature = lines[start..=end]
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().to_string())
        .unwrap_or_default();
    unit.code = lines[start..=end].join("\n");
    unit
}

/// Leading indentation of a line, a tab counting as four columns.
fn indent(line: &str) -> usize {
    let mut n = 0;
    for c in line.chars() {
        match c {
            ' ' => n += 1,
            '\t' => n += 4,
            _ => break,
        }
    }
    n
}

/// A fenced block being read: its marker, the marker's length, the column
/// the marker starts at, the number of `>` quote markers before it and
/// whether a list marker does.
#[derive(Clone, Copy)]
struct Fence {
    ch: char,
    len: usize,
    col: usize,
    quotes: usize,
    listed: bool,
}

/// Skip the `>` markers of block quotes at the start of `line`. Returns the
/// column after them, how many there were, and the rest of the line.
fn skip_quotes(line: &str) -> (usize, usize, &str) {
    let (mut col, mut quotes, mut rest) = (0, 0, line);
    while let Some(after) = rest.trim_start().strip_prefix('>') {
        if indent(rest) > 3 {
            break;
        }
        col += indent(rest) + 1;
        quotes += 1;
        rest = after;
        if let Some(after) = rest.strip_prefix(' ') {
            rest = after;
            col += 1;
        }
    }
    (col, quotes, rest)
}

/// The length of the list marker (`-`, `*`, `+`, `1.`, `1)`) that starts `t`
/// and is followed by a space or tab.
fn list_marker(t: &str) -> Option<usize> {
    let len = if t.starts_with(['-', '*', '+']) {
        1
    } else {
        let digits = t.bytes().take_while(u8::is_ascii_digit).count();
        if !(1..=9).contains(&digits) || !t[digits..].starts_with(['.', ')']) {
            return None;
        }
        digits + 1
    };
    t[len..].starts_with([' ', '\t']).then_some(len)
}

/// The fence a line opens, if any. A fence may sit after block quote markers
/// and one list marker (`- ```sh`), as it does in a list item or a quote.
fn fence_opens(line: &str) -> Option<Fence> {
    let (mut col, quotes, rest) = skip_quotes(line);
    let t = rest.trim_start();
    let listed = list_marker(t).is_some();
    let t = match list_marker(t) {
        Some(marker) => {
            col += indent(rest) + marker;
            let after = &t[marker..];
            if indent(after) > 4 {
                return None;
            }
            col += indent(after);
            after.trim_start()
        }
        None => {
            if indent(rest) > 3 {
                return None;
            }
            col += indent(rest);
            t
        }
    };
    let ch = t.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let len = t.chars().take_while(|&c| c == ch).count();
    // "```code```" is inline code: a backtick fence's info string has none.
    if len < 3 || (ch == '`' && t[len..].contains('`')) {
        return None;
    }
    Some(Fence {
        ch,
        len,
        col,
        quotes,
        listed,
    })
}

/// Whether a line closes `fence`: the same marker, at least as long, with
/// nothing after it, indented at most three columns past the opening marker.
/// A closer in a quote may leave out some of the `>` markers.
fn fence_closes(line: &str, fence: &Fence) -> bool {
    let (col, quotes, rest) = skip_quotes(line);
    if quotes > fence.quotes || col + indent(rest) > fence.col + 3 {
        return false;
    }
    let t = rest.trim_start();
    let run = t.chars().take_while(|&c| c == fence.ch).count();
    run >= fence.len && t[run..].trim().is_empty()
}

/// Whether a line that does not close `fence` ends the quote or list item the
/// fence sits in. A fence outside both runs to the end of the file.
fn fence_container_ends(line: &str, fence: &Fence) -> bool {
    let (col, quotes, rest) = skip_quotes(line);
    let blank = rest.trim().is_empty();
    (fence.quotes > 0 && quotes < fence.quotes)
        || (fence.listed && !blank && col + indent(rest) < fence.col)
}

/// The level and title of an ATX heading line (the title may be empty).
fn atx_heading(line: &str) -> Option<(usize, &str)> {
    if indent(line) > 3 {
        return None;
    }
    let t = line.trim_start();
    let level = t.chars().take_while(|&c| c == '#').count();
    if !(1..=6).contains(&level) {
        return None;
    }
    let rest = &t[level..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let mut title = rest.trim();
    // An optional closing run of `#` counts only after a space.
    let open = title.trim_end_matches('#');
    if open.len() != title.len() && (open.is_empty() || open.ends_with([' ', '\t'])) {
        title = open.trim_end();
    }
    Some((level, title))
}

/// The level of a setext underline: `=` is 1, `-` is 2.
fn setext_level(line: &str) -> Option<usize> {
    if indent(line) > 3 {
        return None;
    }
    let t = line.trim();
    let c = t.chars().next()?;
    if (c != '=' && c != '-') || !t.chars().all(|x| x == c) {
        return None;
    }
    Some(if c == '=' { 1 } else { 2 })
}

fn is_table_row(line: &str) -> bool {
    indent(line) <= 3 && line.trim_start().starts_with('|')
}

fn is_list_item(t: &str) -> bool {
    list_marker(t).is_some()
}

/// A table's delimiter row: `|---|:--:|`.
fn is_delimiter_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|')
        && t.contains('-')
        && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

/// Whether a setext underline below this line would make it a heading.
fn is_paragraph_text(line: &str) -> bool {
    let t = line.trim();
    !(t.is_empty()
        || indent(line) > 3
        || t.starts_with(['|', '>'])
        || is_list_item(t)
        || t.chars()
            .all(|c| matches!(c, '-' | '=' | '*' | '_' | ' ' | '\t')))
}

/// The line the YAML front matter closes at, if the file opens with one.
fn front_matter_end(lines: &[&str]) -> Option<usize> {
    // Pandoc's rule: a blank second line makes the opening `---` a rule.
    if lines.first()?.trim_end() != "---" || lines.get(1)?.trim().is_empty() {
        return None;
    }
    lines
        .iter()
        .skip(1)
        .position(|l| matches!(l.trim_end(), "---" | "..."))
        .map(|p| p + 1)
}

fn end_table(table: &mut Option<usize>, end: usize, blocks: &mut Vec<Block>) {
    if let Some(start) = table.take() {
        if end - start >= 2 {
            blocks.push(Block {
                start,
                end: end - 1,
                is_fence: false,
                closed: false,
            });
        }
    }
}

/// The last non-blank line in `start..end`, or `start`.
fn last_non_blank(lines: &[&str], start: usize, end: usize) -> usize {
    (start..end)
        .rev()
        .find(|&j| !lines[j].trim().is_empty())
        .unwrap_or(start)
}

/// Find every heading and every block, skipping the front matter.
fn scan(lines: &[&str]) -> (Vec<Heading>, Vec<Block>) {
    let mut headings = Vec::new();
    let mut blocks = Vec::new();
    let first = front_matter_end(lines).map_or(0, |e| e + 1);
    // The fence being read and its opening line.
    let mut fence: Option<(Fence, usize)> = None;
    let mut table: Option<usize> = None;
    // The line above is paragraph text a setext underline could turn into a
    // heading, unless the paragraph began in a list item or a block quote
    // (`in_container`): then the underline is a rule, not a heading.
    let mut prev_is_paragraph = false;
    let mut in_container = false;

    for (i, line) in lines.iter().enumerate().skip(first) {
        if let Some((open, start)) = fence {
            if fence_closes(line, &open) {
                blocks.push(Block {
                    start,
                    end: i,
                    is_fence: true,
                    closed: true,
                });
                fence = None;
                continue;
            }
            if !fence_container_ends(line, &open) {
                continue;
            }
            // The container ended without a closing line: the fence stops at
            // its last non-blank line and this line is read as usual.
            blocks.push(Block {
                start,
                end: last_non_blank(lines, start, i),
                is_fence: true,
                closed: false,
            });
            fence = None;
        }
        if let Some(open) = fence_opens(line) {
            end_table(&mut table, i, &mut blocks);
            fence = Some((open, i));
            prev_is_paragraph = false;
            in_container = false;
            continue;
        }
        if is_table_row(line) {
            table.get_or_insert(i);
            prev_is_paragraph = false;
            in_container = false;
            continue;
        }
        end_table(&mut table, i, &mut blocks);
        if let Some((level, title)) = atx_heading(line) {
            if !title.is_empty() {
                headings.push(Heading {
                    line: i,
                    level,
                    title: title.to_string(),
                });
            }
            prev_is_paragraph = false;
            in_container = false;
            continue;
        }
        if prev_is_paragraph && !in_container {
            if let Some(level) = setext_level(line) {
                headings.push(Heading {
                    line: i - 1,
                    level,
                    title: lines[i - 1].trim().to_string(),
                });
                prev_is_paragraph = false;
                continue;
            }
        }
        let t = line.trim();
        if t.is_empty() {
            in_container = false;
        } else if is_list_item(t) || t.starts_with('>') {
            in_container = true;
        } else if !is_paragraph_text(line) && !(in_container && indent(line) > 3) {
            in_container = false;
        }
        prev_is_paragraph = is_paragraph_text(line);
    }

    // A fence that never closes runs to the end of the file.
    if let Some((_, start)) = fence {
        blocks.push(Block {
            start,
            end: last_non_blank(lines, start, lines.len()),
            is_fence: true,
            closed: false,
        });
    }
    end_table(&mut table, lines.len(), &mut blocks);
    (headings, blocks)
}

/// Cuts a section into chunks of at most `MAX_UNIT_LINES` lines and
/// `MAX_UNIT_CHARS` bytes, keeping blocks whole where they fit.
struct Chunker<'a> {
    lines: &'a [&'a str],
    blocks: &'a [Block],
    /// `block_at[i]` is the block line `i` belongs to.
    block_at: Vec<Option<usize>>,
    /// `prefix[i]` is the byte length of the first `i` lines, newlines included.
    prefix: Vec<usize>,
}

impl<'a> Chunker<'a> {
    fn new(lines: &'a [&'a str], blocks: &'a [Block]) -> Self {
        let mut prefix = Vec::with_capacity(lines.len() + 1);
        let mut total = 0usize;
        prefix.push(total);
        for line in lines {
            total += line.len() + 1;
            prefix.push(total);
        }
        let mut block_at = vec![None; lines.len()];
        for (b, block) in blocks.iter().enumerate() {
            block_at[block.start..=block.end].fill(Some(b));
        }
        Chunker {
            lines,
            blocks,
            block_at,
            prefix,
        }
    }

    fn is_blank(&self, i: usize) -> bool {
        self.lines[i].trim().is_empty()
    }

    /// Whether lines `a..=b`, joined with newlines, stay within both caps.
    fn fits(&self, a: usize, b: usize) -> bool {
        b + 1 - a <= MAX_UNIT_LINES && self.prefix[b + 1] - self.prefix[a] - 1 <= MAX_UNIT_CHARS
    }

    /// Drop blank lines from the end of `start..=end`.
    fn trim_end(&self, start: usize, mut end: usize) -> usize {
        while end > start && self.is_blank(end) {
            end -= 1;
        }
        end
    }

    /// Pack the lines `s..=e` into chunks. A line longer than the caps is a
    /// chunk of its own.
    fn chunks(&self, s: usize, e: usize) -> Vec<Chunk> {
        let mut out = Vec::new();
        let mut cur: Option<Chunk> = None;
        let mut i = s;
        while i <= e {
            let block = self.block_at[i].map(|b| Block {
                end: self.blocks[b].end.min(e),
                ..self.blocks[b]
            });
            if block.is_none() && self.is_blank(i) {
                i += 1;
                continue;
            }
            // The next item is one line, or one whole block.
            let end = block.map_or(i, |b| b.end);
            let oversized = block.is_some() && !self.fits(i, end);

            let Some(c) = cur else {
                cur = Some(match block {
                    Some(b) if oversized => self.split_block(&b, i, false, &mut out),
                    _ => Chunk {
                        start: i,
                        end,
                        header: None,
                    },
                });
                i = end + 1;
                continue;
            };
            if self.fits(c.start, end) {
                cur = Some(Chunk { end, ..c });
                i = end + 1;
                continue;
            }
            // A block too big for any chunk starts in the room left here.
            if let Some(b) = block.filter(|_| oversized && self.fits(c.start, i)) {
                let (pe, next) = self.cut_piece(c.start, i, &b);
                if pe >= self.first_piece_floor(&b) {
                    out.push(Chunk { end: pe, ..c });
                    cur = Some(self.split_block(&b, next, true, &mut out));
                    i = end + 1;
                    continue;
                }
            }
            // Overflow: cut at the last blank line outside a block, else just
            // before the item.
            if !oversized {
                let cut = (c.start + 1..i)
                    .rev()
                    .find(|&b| self.block_at[b].is_none() && self.is_blank(b));
                if let Some(b) = cut {
                    out.push(Chunk {
                        end: self.trim_end(c.start, b - 1),
                        ..c
                    });
                    cur = None;
                    i = b + 1;
                    continue;
                }
            }
            out.push(c);
            cur = None;
        }
        out.extend(cur);
        out
    }

    /// The earliest line the first piece of `block` may end at: it has a
    /// content line after a fence's opener, and a data row after a table's
    /// header row and its delimiter row.
    fn first_piece_floor(&self, block: &Block) -> usize {
        let floor = if block.is_fence {
            (block.start + 1..=block.end)
                .find(|&j| !self.is_blank(j))
                .unwrap_or(block.end)
        } else if is_delimiter_row(self.lines[block.start + 1]) {
            block.start + 2
        } else {
            block.start + 1
        };
        floor.min(block.end)
    }

    /// Where the piece of `block` that starts at line `ps` ends, when the
    /// chunk it joins starts at `cs`, and where the next piece starts. Cuts
    /// fall between rows, or between lines at a blank line if possible inside
    /// a fence; the closing line of a fence never ends up alone, and the first
    /// piece is never only a fence's opener or a table's header.
    fn cut_piece(&self, cs: usize, ps: usize, block: &Block) -> (usize, usize) {
        let floor = if ps == block.start {
            self.first_piece_floor(block)
        } else {
            ps
        };
        let mut pe = ps;
        while pe < block.end && self.fits(cs, pe + 1) {
            pe += 1;
        }
        if pe == block.end {
            return (pe, pe + 1);
        }
        let mut next = pe + 1;
        if block.is_fence {
            let blank = (ps + 1..=pe + 1)
                .rev()
                .find(|&b| self.is_blank(b) && b > floor);
            if let Some(b) = blank {
                pe = b - 1;
                next = b + 1;
            }
        }
        let mut last = self.trim_end(ps, pe);
        if block.closed && last > floor && (last + 1..block.end).all(|j| self.is_blank(j)) {
            next = last;
            last = self.trim_end(ps, last - 1);
        }
        (last, next)
    }

    /// Cut the part of an oversized block that starts at line `ps` into pieces
    /// within the caps. All pieces but the last go to `out`; the last is
    /// returned, still open for the text that follows. Every piece carries the
    /// block's first line as header, except the first when `continued` is
    /// false.
    fn split_block(
        &self,
        block: &Block,
        mut ps: usize,
        continued: bool,
        out: &mut Vec<Chunk>,
    ) -> Chunk {
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        while ps <= block.end {
            if self.is_blank(ps) {
                ps += 1;
                continue;
            }
            let (pe, next) = self.cut_piece(ps, ps, block);
            pieces.push((ps, pe));
            ps = next;
        }
        let last = pieces.len() - 1;
        for (k, &(start, end)) in pieces[..last].iter().enumerate() {
            out.push(Chunk {
                start,
                end,
                header: (continued || k > 0).then_some(block.start),
            });
        }
        let (start, end) = pieces[last];
        Chunk {
            start,
            end,
            header: (continued || last > 0).then_some(block.start),
        }
    }
}
