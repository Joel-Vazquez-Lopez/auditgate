//! AuditGate: evidence-grounded claim auditing with principled abstention.
mod acquisition;
mod audit_store;
mod bm25;
mod corpus;
mod decision;
mod document;
mod extraction;
mod grounding;
mod legacy;
mod limits;
mod log;
mod models;
mod overlap;
mod pipeline;
mod policy;
mod server;
mod tacer;
mod web;

use clap::{Args, Parser, Subcommand};
use std::io::{BufRead, Write};
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "auditgate",
    version,
    about = "Evidence-grounded claim auditing with principled abstention"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct Common {
    /// Evidence corpus (JSONL: document_id, title, passages[].text).
    #[arg(long, default_value = "examples/corpus.jsonl")]
    corpus: String,
    /// Versioned policy file.
    #[arg(long, default_value = "config/policy.v2.json")]
    policy: String,
    /// Base URL of the local model service.
    #[arg(
        long,
        env = "AUDITGATE_MODEL_SERVICE",
        default_value = "http://127.0.0.1:8001"
    )]
    model_service: String,
    /// Use the deterministic lexical stub instead of the model service (tests and demos without
    /// models). Its outputs are NOT verification results; claims are split into sentences.
    #[arg(long)]
    stub_models: bool,
    /// Address of the web search service, used only when the TAVILY_API_KEY variable is set.
    #[arg(
        long,
        env = "AUDITGATE_WEB_SEARCH_URL",
        default_value = "https://api.tavily.com"
    )]
    web_search_url: String,
    /// Policy of the groundedness check (POST /v1/check, check-claims).
    #[arg(
        long,
        env = "AUDITGATE_GROUNDING_POLICY",
        default_value = "config/policy.grounding.v1.json"
    )]
    grounding_policy: String,
}

#[derive(Subcommand)]
enum Command {
    /// Audit a text and print the structured result as JSON.
    Audit {
        #[command(flatten)]
        common: Common,
        /// Search the web for evidence instead of using the corpus (needs TAVILY_API_KEY; sends each claim to Tavily).
        #[arg(long)]
        web: bool,
        text: String,
    },
    /// Run the HTTP API and the demo page.
    Serve {
        #[command(flatten)]
        common: Common,
        #[arg(long, env = "AUDITGATE_ADDR", default_value = "127.0.0.1:3000")]
        addr: String,
        /// Append-only audit log (JSON Lines). Omit with --no-audit-log.
        #[arg(long, default_value = "audit/audit_log.jsonl")]
        audit_log: String,
        #[arg(long)]
        no_audit_log: bool,
        /// Audits that may run at once; more are answered with 429.
        #[arg(long, env = "AUDITGATE_MAX_CONCURRENT", default_value_t = 4)]
        max_concurrent: usize,
        /// hashed (default): no submitted text is stored; full: also store input and claim texts.
        #[arg(long, value_enum, default_value = "hashed")]
        privacy: audit_store::Privacy,
        /// Checks one visitor may run per hour (0 = no limit). For a public demo.
        #[arg(long, env = "AUDITGATE_VISITOR_CHECKS_PER_HOUR", default_value_t = 0)]
        visitor_checks_per_hour: u32,
        /// Checks all visitors together may run per hour (0 = no limit).
        #[arg(long, env = "AUDITGATE_TOTAL_CHECKS_PER_HOUR", default_value_t = 0)]
        total_checks_per_hour: u32,
        /// Behind a reverse proxy: identify visitors by the first X-Forwarded-For address.
        #[arg(long, env = "AUDITGATE_BEHIND_PROXY")]
        behind_proxy: bool,
    },
    /// Evaluation: BM25 document ranking for each claim in a JSONL file ({claim_id, text}).
    Retrieve {
        #[arg(long)]
        corpus: String,
        #[arg(long)]
        input: String,
        #[arg(long, default_value_t = 10)]
        k: usize,
    },
    /// Evaluation: audit each claim of a JSONL file ({claim_id, text}) without claim extraction.
    AuditClaims {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        input: String,
        #[arg(long)]
        output: String,
    },
    /// Evaluation: score each (document, claim) pair of a JSONL file ({id, document, claim}) with the
    /// groundedness check; writes {id, score} lines.
    CheckClaims {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        input: String,
        #[arg(long)]
        output: String,
    },
    /// The earlier web-retrieval + TACER pipeline (needs a Tavily API key; not reproducible).
    Legacy { claim: String },
}

fn engine(common: &Common) -> Result<pipeline::Engine, String> {
    models::set_service_url(&common.model_service);
    let mut policy = policy::Policy::load(&common.policy)?;
    if common.stub_models {
        policy.extraction = policy::ExtractionMode::Sentences;
        policy.version = format!("{}+stub-models", policy.version);
        log::event(
            "warn",
            "stub_models",
            serde_json::json!({"message": "lexical stub in use: results are not model verification"}),
        );
    }
    let documents = corpus::load_corpus(&common.corpus)?;
    log::event(
        "info",
        "engine_ready",
        serde_json::json!({
            "policy": policy.version, "corpus": common.corpus, "documents": documents.len(), "model_service": common.model_service,
        }),
    );
    let web = std::env::var("TAVILY_API_KEY")
        .ok()
        .filter(|key| !key.trim().is_empty())
        .map(|key| web::WebSearch::new(&common.web_search_url, key.trim()));
    Ok(pipeline::Engine {
        web,
        index: bm25::BM25::new(documents),
        policy,
        models: if common.stub_models {
            Box::new(models::StubModels)
        } else {
            Box::new(models::HttpModels::new(&common.model_service))
        },
    })
}

fn grounding_policy(common: &Common) -> Result<grounding::GroundingPolicy, String> {
    let mut policy = grounding::GroundingPolicy::load(&common.grounding_policy)?;
    if common.stub_models {
        policy.version = format!("{}+stub-models", policy.version);
    }
    Ok(policy)
}

fn read_claims(path: &str) -> Result<Vec<serde_json::Value>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    std::io::BufReader::new(file)
        .lines()
        .map(|l| {
            l.map_err(|e| e.to_string())
                .and_then(|l| serde_json::from_str(&l).map_err(|e| format!("{path}: {e}")))
        })
        .collect()
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Audit { common, web, text } => {
            let engine = engine(&common)?;
            let source = if web {
                pipeline::Source::Web
            } else {
                pipeline::Source::Corpus
            };
            let audit = engine
                .audit_text(&text, source)
                .map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&audit).unwrap());
        }
        Command::Serve {
            common,
            addr,
            audit_log,
            no_audit_log,
            max_concurrent,
            privacy,
            visitor_checks_per_hour,
            total_checks_per_hour,
            behind_proxy,
        } => {
            let engine = engine(&common)?;
            let store = (!no_audit_log)
                .then(|| audit_store::AuditStore::new(audit_log.clone().into(), privacy));
            let grounding = grounding_policy(&common)?;
            let state = Arc::new(server::AppState {
                engine,
                grounding,
                store,
                slots: Arc::new(tokio::sync::Semaphore::new(max_concurrent)),
                limits: limits::Limits::new(visitor_checks_per_hour, total_checks_per_hour),
                behind_proxy,
                corpus: std::path::Path::new(&common.corpus)
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                model_service: (!common.stub_models)
                    .then(|| models::HttpModels::new(&common.model_service)),
            });
            let runtime = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| format!("cannot bind {addr}: {e}"))?;
                log::event("info", "listening", serde_json::json!({ "addr": addr, "audit_log": (!no_audit_log).then_some(audit_log), "privacy": privacy }));
                axum::serve(listener, server::router(state).into_make_service_with_connect_info::<std::net::SocketAddr>()).await.map_err(|e| e.to_string())
            })?;
        }
        Command::Retrieve { corpus, input, k } => {
            let index = bm25::BM25::new(corpus::load_corpus(&corpus)?);
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            for claim in read_claims(&input)? {
                let text = claim["text"].as_str().unwrap_or_default();
                let docs: Vec<_> = index
                    .search(text, k)
                    .into_iter()
                    .map(|(d, s)| serde_json::json!({ "document_id": d.document_id, "score": s }))
                    .collect();
                writeln!(
                    out,
                    "{}",
                    serde_json::json!({ "claim_id": claim["claim_id"], "documents": docs })
                )
                .map_err(|e| e.to_string())?;
            }
        }
        Command::AuditClaims {
            common,
            input,
            output,
        } => {
            let engine = engine(&common)?;
            let mut file = std::fs::File::create(&output).map_err(|e| format!("{output}: {e}"))?;
            for claim in read_claims(&input)? {
                let c = pipeline::Claim {
                    text: claim["text"].as_str().unwrap_or_default().to_string(),
                    source_index: 0,
                    source_text: claim["text"].as_str().unwrap_or_default().to_string(),
                    verifiable: true,
                };
                let mut timings = pipeline::Timings::default();
                let start = std::time::Instant::now();
                let audit = engine
                    .audit_claim(&c, pipeline::Source::Corpus, &mut timings, &mut Vec::new())
                    .map_err(|e| e.to_string())?;
                timings.total_ms = start.elapsed().as_millis();
                let row = serde_json::json!({ "claim_id": claim["claim_id"], "gold": claim["gold"], "audit": audit, "timings": timings });
                writeln!(file, "{row}").map_err(|e| e.to_string())?;
            }
        }
        Command::CheckClaims {
            common,
            input,
            output,
        } => {
            let engine = engine(&common)?;
            let policy = grounding_policy(&common)?;
            let mut file = std::fs::File::create(&output).map_err(|e| format!("{output}: {e}"))?;
            for row in read_claims(&input)? {
                let doc = grounding::InputDocument {
                    id: "doc-1".into(),
                    title: None,
                    text: row["document"].as_str().unwrap_or_default().to_string(),
                };
                let claim = row["claim"].as_str().unwrap_or_default();
                let (score, evidence, _) =
                    grounding::score_claim(engine.models.as_ref(), &policy, &[doc], claim)
                        .map_err(|e| e.to_string())?;
                let line =
                    serde_json::json!({ "id": row["id"], "score": score, "evidence": evidence });
                writeln!(file, "{line}").map_err(|e| e.to_string())?;
            }
        }
        Command::Legacy { claim } => legacy::run(legacy::Args {
            claim,
            corpus: None,
        }),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        log::event("error", "fatal", serde_json::json!({ "message": e }));
        std::process::exit(1);
    }
}
