//! Hourly limits on checks, for a public demo: one allowance per visitor and one for everybody.
//! Counts live in memory only and are reset every hour; no address is written anywhere.
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const WINDOW: Duration = Duration::from_secs(3600);

pub struct Limits {
    /// 0 = no limit.
    pub per_visitor: u32,
    /// 0 = no limit.
    pub total: u32,
    counts: Mutex<Counts>,
}

struct Counts {
    since: Instant,
    total: u32,
    visitors: HashMap<String, u32>,
}

impl Limits {
    pub fn new(per_visitor: u32, total: u32) -> Self {
        Self {
            per_visitor,
            total,
            counts: Mutex::new(Counts {
                since: Instant::now(),
                total: 0,
                visitors: HashMap::new(),
            }),
        }
    }

    /// Counts one check for `visitor`, or returns the seconds until the window resets if a limit is reached.
    pub fn take(&self, visitor: &str) -> Result<(), u64> {
        if self.per_visitor == 0 && self.total == 0 {
            return Ok(());
        }
        let mut c = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        if c.since.elapsed() >= WINDOW {
            *c = Counts {
                since: Instant::now(),
                total: 0,
                visitors: HashMap::new(),
            };
        }
        let used = c.visitors.get(visitor).copied().unwrap_or(0);
        if (self.total > 0 && c.total >= self.total)
            || (self.per_visitor > 0 && used >= self.per_visitor)
        {
            return Err(WINDOW.saturating_sub(c.since.elapsed()).as_secs().max(1));
        }
        c.total += 1;
        if self.per_visitor > 0 {
            c.visitors.insert(visitor.to_string(), used + 1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_count_per_visitor_and_in_total() {
        let off = Limits::new(0, 0);
        assert!((0..100).all(|_| off.take("a").is_ok()));
        let l = Limits::new(2, 3);
        assert!(l.take("a").is_ok() && l.take("a").is_ok());
        assert!(l.take("a").is_err());
        assert!(l.take("b").is_ok());
        assert!(l.take("c").is_err(), "total of 3 reached");
    }
}
