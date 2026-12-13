//! Groundedness: does an AI answer say only what the given documents say? (POST /v1/check)
//!
//! Offsets are counted in characters (Unicode scalar values), so a page can highlight without searching.

use serde::Serialize;

/// Longest run of words kept as one sentence when a text has no sentence ends (lists, long lines).
const MAX_SENTENCE_WORDS: usize = 120;

/// A trimmed piece of a text and where it is: `start..end` in characters.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Span {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// Sentences with their positions; same boundaries as `pipeline::split_sentences`, plus a cut every
/// `MAX_SENTENCE_WORDS` words inside runs without a boundary.
pub fn sentence_spans(text: &str) -> Vec<Span> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut begin = 0;
    for i in 0..chars.len() {
        let c = chars[i];
        let end =
            matches!(c, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if end || c == '\n' {
            push_trimmed(&chars, begin, i + 1, &mut out);
            begin = i + 1;
        }
    }
    push_trimmed(&chars, begin, chars.len(), &mut out);
    out
}

/// Adds `chars[from..to]` trimmed, cut into pieces of at most `MAX_SENTENCE_WORDS` words.
fn push_trimmed(chars: &[char], from: usize, to: usize, out: &mut Vec<Span>) {
    let (mut a, mut b) = (from, to);
    while a < b && chars[a].is_whitespace() {
        a += 1;
    }
    while b > a && chars[b - 1].is_whitespace() {
        b -= 1;
    }
    while a < b {
        // Find the end of word number MAX_SENTENCE_WORDS, if the piece has that many.
        let (mut words, mut in_word, mut cut) = (0, false, b);
        for (i, ch) in chars.iter().enumerate().take(b).skip(a) {
            if ch.is_whitespace() {
                if in_word && words == MAX_SENTENCE_WORDS {
                    cut = i;
                    break;
                }
                in_word = false;
            } else if !in_word {
                in_word = true;
                words += 1;
            }
        }
        out.push(Span {
            text: chars[a..cut].iter().collect(),
            start: a,
            end: cut,
        });
        a = cut;
        while a < b && chars[a].is_whitespace() {
            a += 1;
        }
    }
}

/// A window of whole sentences of one document.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Chunk {
    pub document: usize,
    pub start: usize,
    pub end: usize,
    pub text: String,
}

/// Whole sentences up to `max_words` words per chunk; each chunk after the first starts with the last sentence of
/// the previous one, so a statement spanning a boundary is seen whole at least once.
pub fn chunks(doc_index: usize, text: &str, max_words: usize) -> Vec<Chunk> {
    let spans = sentence_spans(text);
    let words: Vec<usize> = spans
        .iter()
        .map(|s| s.text.split_whitespace().count())
        .collect();
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut first = 0;
    while first < spans.len() {
        let (mut last, mut total) = (first, words[first]);
        while last + 1 < spans.len() && total + words[last + 1] <= max_words {
            last += 1;
            total += words[last];
        }
        let (start, end) = (spans[first].start, spans[last].end);
        out.push(Chunk {
            document: doc_index,
            start,
            end,
            text: chars[start..end].iter().collect(),
        });
        if last + 1 >= spans.len() {
            break;
        }
        first = if last > first { last } else { last + 1 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(text: &str, start: usize, end: usize) -> String {
        text.chars().skip(start).take(end - start).collect()
    }

    #[test]
    fn spans_match_split_sentences_and_index_chars() {
        let t = "Café opens at 9. Ünïcode ✓ works!  Last";
        let s = sentence_spans(t);
        assert_eq!(
            s.iter().map(|x| x.text.as_str()).collect::<Vec<_>>(),
            crate::pipeline::split_sentences(t)
        );
        for x in &s {
            assert_eq!(slice(t, x.start, x.end), x.text);
        }
    }

    #[test]
    fn repeated_sentences_get_distinct_offsets() {
        let s = sentence_spans("It rains. It rains.");
        assert_eq!((s[0].start, s[1].start), (0, 10));
    }

    #[test]
    fn long_runs_without_periods_are_cut() {
        let t = vec!["word"; 300].join(" ");
        let s = sentence_spans(&t);
        assert!(s.len() >= 3);
        assert!(s.iter().all(|x| x.text.split_whitespace().count() <= 120));
        for x in &s {
            assert_eq!(slice(&t, x.start, x.end), x.text);
        }
    }

    #[test]
    fn chunks_respect_size_and_overlap_one_sentence() {
        let t = (0..40)
            .map(|i| format!("Sentence number {i} has six words."))
            .collect::<Vec<_>>()
            .join(" ");
        let c = chunks(0, &t, 30);
        assert!(c.len() > 1);
        assert!(c.iter().all(|c| c.text.split_whitespace().count() <= 30));
        assert!(c.windows(2).all(|w| w[1].start < w[0].end));
        assert_eq!(c.last().unwrap().end, t.chars().count());
        for x in &c {
            assert_eq!(slice(&t, x.start, x.end), x.text);
        }
    }
}
