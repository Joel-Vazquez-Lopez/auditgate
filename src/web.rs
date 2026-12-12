//! Optional web evidence (Tavily Search). Off unless TAVILY_API_KEY is set. Claims are sent to the
//! search service and results change over time, so this mode is not covered by the evaluation.
//! Only the excerpts returned by the search service are used: this server never opens result pages.
use crate::corpus::{Document, Passage};
use crate::models::ModelError;
use serde::Deserialize;
use std::collections::HashSet;
use std::time::Duration;

/// Each claim costs one paid search, so web audits are limited per text.
pub const MAX_WEB_CLAIMS: usize = 10;
/// Longest query sent to the search service.
const MAX_QUERY_CHARS: usize = 400;

pub struct WebSearch {
    url: String,
    key: String,
    client: reqwest::blocking::Client,
}

#[derive(Deserialize)]
struct SearchResponse {
    results: Vec<SearchResult>,
}

#[derive(Deserialize)]
struct SearchResult {
    url: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    score: f64,
}

fn failed(message: String) -> ModelError {
    ModelError {
        code: "web_search_failed",
        message,
    }
}

impl WebSearch {
    pub fn new(base_url: &str, key: &str) -> Self {
        Self {
            url: format!("{}/search", base_url.trim_end_matches('/')),
            key: key.to_string(),
            client: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("HTTP client"),
        }
    }

    /// Search results as documents (id = page URL, passages = sentences of the excerpts), with their score.
    pub fn search(&self, claim: &str, limit: usize) -> Result<Vec<(Document, f64)>, ModelError> {
        let query: String = claim.chars().take(MAX_QUERY_CHARS).collect();
        // Errors are reported without the request URL or key.
        let response = self
            .client
            .post(&self.url)
            .bearer_auth(&self.key)
            .json(&serde_json::json!({
                "query": query, "max_results": limit, "search_depth": "advanced", "chunks_per_source": 3,
            }))
            .send()
            .map_err(|e| failed(format!("The web search did not answer: {}", e.without_url())))?;
        let status = response.status();
        if !status.is_success() {
            return Err(failed(match status.as_u16() {
                401 | 403 => "The web search rejected the API key.".into(),
                429 | 432 | 433 => "The web search limit has been reached.".into(),
                code => format!("The web search returned HTTP {code}."),
            }));
        }
        let body: SearchResponse = response
            .json()
            .map_err(|e| failed(format!("Unexpected web search answer: {}", e.without_url())))?;
        Ok(documents(body.results, limit))
    }
}

fn documents(results: Vec<SearchResult>, limit: usize) -> Vec<(Document, f64)> {
    let mut seen = HashSet::new();
    results
        .into_iter()
        .filter(|r| r.url.starts_with("https://") || r.url.starts_with("http://"))
        .filter(|r| seen.insert(r.url.clone()))
        .filter_map(|r| {
            let passages: Vec<Passage> = r
                .content
                .split("[...]")
                .flat_map(crate::pipeline::split_sentences)
                .map(|text| Passage { text })
                .collect();
            (!passages.is_empty()).then(|| {
                let title = if r.title.trim().is_empty() {
                    r.url.clone()
                } else {
                    r.title
                };
                (
                    Document {
                        document_id: r.url,
                        title,
                        passages,
                    },
                    r.score,
                )
            })
        })
        .take(limit)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(url: &str, content: &str) -> SearchResult {
        SearchResult {
            url: url.into(),
            title: "T".into(),
            content: content.into(),
            score: 0.5,
        }
    }

    #[test]
    fn results_become_documents_without_unsafe_links_duplicates_or_empty_pages() {
        let docs = documents(
            vec![
                result("javascript:alert(1)", "Bad."),
                result("https://a.org/1", "One. Two. [...] Three."),
                result("https://a.org/1", "Duplicate."),
                result("https://a.org/2", "  "),
            ],
            5,
        );
        assert_eq!(docs.len(), 1);
        let texts: Vec<_> = docs[0].0.passages.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(texts, ["One.", "Two.", "Three."]);
    }
}
