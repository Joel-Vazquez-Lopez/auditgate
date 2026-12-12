//! Structured logs: one JSON object per line on stderr.
pub fn event(level: &str, event: &str, fields: serde_json::Value) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut line = serde_json::json!({ "ts": crate::audit_store::format_rfc3339(secs), "level": level, "event": event });
    if let (Some(obj), serde_json::Value::Object(extra)) = (line.as_object_mut(), fields) {
        obj.extend(extra);
    }
    eprintln!("{line}");
}
