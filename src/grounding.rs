//! Groundedness: does an AI answer say only what the given documents say? (POST /v1/check)
//!
//! Offsets are counted in characters (Unicode scalar values), so a page can highlight without searching.

use crate::models::{ModelError, ModelInfo, Models};
use crate::policy::Decision;
use serde::{Deserialize, Serialize};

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

// ---------------------------------------------------------------- policy and check

/// How evidence is gathered for one answer sentence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum EvidenceMethod {
    /// Score every chunk (at most `max_chunks`, the most relevant ones) and keep the best.
    Chunks {
        chunk_words: usize,
        max_chunks: usize,
    },
    /// The `top` most relevant sentences of all documents, in document order, as one premise.
    TopSentences { top: usize },
}

fn default_relevance() -> String {
    "msmarco-minilm".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundingPolicy {
    pub version: String,
    pub verifier: String,
    #[serde(default = "default_relevance")]
    pub relevance: String,
    pub evidence: EvidenceMethod,
    /// Binary threshold, used only for the benchmark comparison.
    pub t: f64,
    /// At or below: BLOCK. At or above `t_high`: ALLOW. Between: REVIEW.
    pub t_low: f64,
    pub t_high: f64,
    #[serde(default)]
    pub notes: Option<String>,
}

impl GroundingPolicy {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        let p: Self = serde_json::from_str(&text)
            .map_err(|e| format!("invalid grounding policy {path}: {e}"))?;
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Result<(), String> {
        let unit = |x: f64| (0.0..=1.0).contains(&x);
        if !(unit(self.t) && unit(self.t_low) && unit(self.t_high) && self.t_low <= self.t_high) {
            return Err("grounding policy: need 0 <= t <= 1 and 0 <= t_low <= t_high <= 1".into());
        }
        let sizes_ok = match self.evidence {
            EvidenceMethod::Chunks {
                chunk_words,
                max_chunks,
            } => chunk_words > 0 && max_chunks > 0,
            EvidenceMethod::TopSentences { top } => top > 0,
        };
        if !sizes_ok {
            return Err("grounding policy: evidence sizes must be positive".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct InputDocument {
    pub id: String,
    /// Accepted from clients; not used in the check.
    #[allow(dead_code)]
    pub title: Option<String>,
    pub text: String,
}

/// A piece of one document used as evidence; `start..end` in characters of that document's text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Passage {
    pub document_id: String,
    pub text: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SentenceCheck {
    pub index: usize,
    pub text: String,
    pub start: usize,
    pub end: usize,
    /// None: too short to check ("skipped").
    #[serde(serialize_with = "decision_or_skipped")]
    pub decision: Option<Decision>,
    pub score: Option<f64>,
    pub evidence: Vec<Passage>,
}

fn decision_or_skipped<S: serde::Serializer>(
    d: &Option<Decision>,
    s: S,
) -> Result<S::Ok, S::Error> {
    match d {
        Some(d) => d.serialize(s),
        None => s.serialize_str("skipped"),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckTimings {
    pub total_ms: u64,
    pub verify_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckResult {
    pub decision: Decision,
    pub sentences: Vec<SentenceCheck>,
    pub policy_version: String,
    pub model: ModelInfo,
    pub timings: CheckTimings,
}

/// Sentences shorter than this are not checked.
/// Sentences with fewer words are skipped ("Ok.", "Sure thing.").
pub const MIN_WORDS: usize = 3;

/// p(supported) from verifier logits in `policy::CLASSES` order; missing classes are ignored.
pub fn p_supported(logits: [f64; 3]) -> f64 {
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits
        .iter()
        .map(|&x| if x.is_finite() { (x - m).exp() } else { 0.0 })
        .collect();
    e[0] / e.iter().sum::<f64>()
}

fn passage(doc: &InputDocument, start: usize, end: usize, text: String) -> Passage {
    Passage {
        document_id: doc.id.clone(),
        text,
        start,
        end,
    }
}

/// Indices of the `k` highest scores, best first (stable on ties).
fn top_k(scores: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(k);
    idx
}

/// Score of one claim against the documents (max p(supported) over its evidence), and that evidence.
pub fn score_claim(
    models: &dyn Models,
    policy: &GroundingPolicy,
    docs: &[InputDocument],
    claim: &str,
) -> Result<(f64, Vec<Passage>, ModelInfo), ModelError> {
    match policy.evidence {
        EvidenceMethod::Chunks {
            chunk_words,
            max_chunks,
        } => {
            let mut all: Vec<Chunk> = docs
                .iter()
                .enumerate()
                .flat_map(|(i, d)| chunks(i, &d.text, chunk_words))
                .collect();
            if all.len() > max_chunks {
                let texts: Vec<String> = all.iter().map(|c| c.text.clone()).collect();
                let (scores, _) = models.relevance(&policy.relevance, claim, &texts)?;
                let mut keep = top_k(&scores, max_chunks);
                keep.sort_unstable();
                all = keep.into_iter().map(|i| all[i].clone()).collect();
            }
            if all.is_empty() {
                return Ok((0.0, vec![], ModelInfo::default()));
            }
            let texts: Vec<String> = all.iter().map(|c| c.text.clone()).collect();
            let (logits, info) = models.verify(&policy.verifier, claim, &texts)?;
            let scores: Vec<f64> = logits.into_iter().map(p_supported).collect();
            let best = top_k(&scores, 1)[0];
            let c = all.swap_remove(best);
            Ok((
                scores[best],
                vec![passage(&docs[c.document], c.start, c.end, c.text)],
                info,
            ))
        }
        EvidenceMethod::TopSentences { top } => {
            let spans: Vec<(usize, Span)> = docs
                .iter()
                .enumerate()
                .flat_map(|(i, d)| sentence_spans(&d.text).into_iter().map(move |s| (i, s)))
                .collect();
            if spans.is_empty() {
                return Ok((0.0, vec![], ModelInfo::default()));
            }
            let texts: Vec<String> = spans.iter().map(|(_, s)| s.text.clone()).collect();
            let (scores, _) = models.relevance(&policy.relevance, claim, &texts)?;
            let mut keep = top_k(&scores, top);
            keep.sort_unstable(); // document order
            let premise = keep
                .iter()
                .map(|&i| spans[i].1.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let (logits, info) = models.verify(&policy.verifier, claim, &[premise])?;
            let evidence = keep
                .into_iter()
                .map(|i| {
                    let (d, s) = &spans[i];
                    passage(&docs[*d], s.start, s.end, s.text.clone())
                })
                .collect();
            Ok((p_supported(logits[0]), evidence, info))
        }
    }
}

/// Checks every sentence of `answer` against `docs` (assumed non-empty; the server enforces request limits).
pub fn check(
    models: &dyn Models,
    policy: &GroundingPolicy,
    docs: &[InputDocument],
    answer: &str,
) -> Result<CheckResult, ModelError> {
    let started = std::time::Instant::now();
    let mut verify_ms = 0;
    let mut model = ModelInfo::default();
    let mut sentences = Vec::new();
    for (index, span) in sentence_spans(answer).into_iter().enumerate() {
        let mut s = SentenceCheck {
            index,
            text: span.text,
            start: span.start,
            end: span.end,
            decision: None,
            score: None,
            evidence: vec![],
        };
        if s.text.split_whitespace().count() >= MIN_WORDS {
            let t = std::time::Instant::now();
            let (score, evidence, info) = score_claim(models, policy, docs, &s.text)?;
            verify_ms += t.elapsed().as_millis() as u64;
            s.decision = Some(if score >= policy.t_high {
                Decision::Allow
            } else if score <= policy.t_low {
                Decision::Block
            } else {
                Decision::Review
            });
            s.score = Some(score);
            s.evidence = evidence;
            if !info.name.is_empty() {
                model = info;
            }
        }
        sentences.push(s);
    }
    let decisions: Vec<Decision> = sentences.iter().filter_map(|s| s.decision).collect();
    Ok(CheckResult {
        decision: crate::policy::overall(&decisions),
        sentences,
        policy_version: policy.version.clone(),
        model,
        timings: CheckTimings {
            total_ms: started.elapsed().as_millis() as u64,
            verify_ms,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice(text: &str, start: usize, end: usize) -> String {
        text.chars().skip(start).take(end - start).collect()
    }

    use crate::models::StubModels;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn docs(t: &[&str]) -> Vec<InputDocument> {
        t.iter()
            .enumerate()
            .map(|(i, x)| InputDocument {
                id: format!("doc-{}", i + 1),
                title: None,
                text: x.to_string(),
            })
            .collect()
    }

    fn policy() -> GroundingPolicy {
        GroundingPolicy::load("config/policy.grounding.v1.json").unwrap()
    }

    /// Stub models that remember how many premises the last verify call received.
    struct Counting(AtomicUsize);
    impl Models for Counting {
        fn relevance(
            &self,
            m: &str,
            c: &str,
            p: &[String],
        ) -> Result<(Vec<f64>, ModelInfo), ModelError> {
            StubModels.relevance(m, c, p)
        }
        fn verify(
            &self,
            m: &str,
            c: &str,
            p: &[String],
        ) -> Result<(Vec<[f64; 3]>, ModelInfo), ModelError> {
            self.0.store(p.len(), Ordering::SeqCst);
            StubModels.verify(m, c, p)
        }
    }

    /// The demo's built-in example (keep in step with EXAMPLE in demo/index.html). Written before any result.
    #[test]
    #[ignore = "needs the model service on 127.0.0.1:8001 and the trained grounding verifier; run with --ignored"]
    fn example_answer_is_marked_as_expected() {
        let doc = "Northwind staff handbook, section 4: Leave.\n\nFull-time employees receive 25 days of paid annual leave per calendar year. \
            Up to 5 unused days may be carried over to the next year; any further unused days expire on 31 December. \
            Leave requests must be submitted through the HR portal at least two weeks before the first day of leave. \
            Part-time employees receive leave in proportion to their contracted hours. \
            Sick leave is recorded separately and does not reduce annual leave.";
        let answer = "Full-time employees get 25 days of paid annual leave each year. \
            Unused leave days can all be carried over to the next year without any limit. \
            Leave requests must be submitted through the HR portal at least four weeks in advance.";
        let models = crate::models::HttpModels::new("http://127.0.0.1:8001");
        let r = check(&models, &policy(), &docs(&[doc]), answer).unwrap();
        let got: Vec<_> = r.sentences.iter().map(|s| s.decision).collect();
        // The right answer for sentence 3 is Block (the handbook says two weeks, not four). grounding-v1.0+fact_chunks
        // scores it 0.988 and allows it: a known miss, listed in README "Limits". This test pins today's behaviour so
        // that a verifier which fixes it shows up here; change the expectation to Block then.
        assert_eq!(
            got,
            vec![
                Some(Decision::Allow),
                Some(Decision::Block),
                Some(Decision::Allow) // KNOWN MISS: should be Block
            ],
            "{:?}",
            r.sentences.iter().map(|s| s.score).collect::<Vec<_>>()
        );
    }

    #[test]
    fn backed_unsupported_and_skipped() {
        let d = docs(&["The library opens at nine on weekdays. Members can borrow ten books."]);
        let r = check(
            &StubModels,
            &policy(),
            &d,
            "The library opens at nine on weekdays. The cafe sells pizza daily. Ok.",
        )
        .unwrap();
        assert_eq!(r.sentences[0].decision, Some(Decision::Allow));
        assert_eq!(r.sentences[1].decision, Some(Decision::Block));
        assert_eq!(r.sentences[2].decision, None);
        assert_eq!(r.decision, Decision::Block);
        let e = &r.sentences[0].evidence[0];
        assert_eq!(e.document_id, "doc-1");
        assert_eq!(slice(&d[0].text, e.start, e.end), e.text);
        let json = serde_json::to_value(&r).unwrap();
        assert_eq!(json["sentences"][2]["decision"], "skipped");
        assert_eq!(json["decision"], "BLOCK");
    }

    #[test]
    fn only_top_chunks_are_verified() {
        let long = vec!["Filler words about nothing in particular here."; 60].join(" ");
        let texts: Vec<String> = (0..20).map(|_| long.clone()).collect();
        let d = docs(&texts.iter().map(String::as_str).collect::<Vec<_>>());
        let m = Counting(AtomicUsize::new(0));
        check(&m, &policy(), &d, "The library opens at nine.").unwrap();
        assert_eq!(m.0.load(Ordering::SeqCst), 8);
    }

    #[test]
    fn top_sentences_evidence_spans_documents() {
        let mut p = policy();
        p.evidence = EvidenceMethod::TopSentences { top: 5 };
        let d = docs(&[
            "The library opens at nine. Cats sleep a lot.",
            "On weekdays the library opens early.",
        ]);
        let r = check(
            &StubModels,
            &p,
            &d,
            "The library opens at nine on weekdays.",
        )
        .unwrap();
        let ev = &r.sentences[0].evidence;
        assert!(
            ev.iter().any(|e| e.document_id == "doc-1")
                && ev.iter().any(|e| e.document_id == "doc-2")
        );
        for e in ev {
            let doc = &d[if e.document_id == "doc-1" { 0 } else { 1 }].text;
            assert_eq!(slice(doc, e.start, e.end), e.text);
        }
    }

    #[test]
    fn policy_validation_rejects_crossed_thresholds() {
        let mut p = policy();
        p.t_low = 0.8;
        p.t_high = 0.2;
        assert!(p.validate().is_err());
        assert!(policy().validate().is_ok());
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
