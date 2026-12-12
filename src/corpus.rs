//! Local evidence corpus: JSONL, one document per line,
//! `{"document_id": "...", "title": "...", "passages": [{"text": "..."}]}`.
use serde::Deserialize;

#[derive(Deserialize, Debug, Clone)]
pub struct Document {
    pub document_id: String,
    pub title: String,
    pub passages: Vec<Passage>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Passage {
    pub text: String,
}

pub fn load_corpus(path: &str) -> Result<Vec<Document>, String> {
    let raw =
        std::fs::read_to_string(path).map_err(|e| format!("could not read corpus {path}: {e}"))?;
    let documents: Vec<Document> = raw
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| serde_json::from_str(line).map_err(|e| format!("{path}:{}: {e}", i + 1)))
        .collect::<Result<_, _>>()?;
    if documents.is_empty() {
        return Err(format!("corpus {path} contains no documents"));
    }
    Ok(documents)
}
