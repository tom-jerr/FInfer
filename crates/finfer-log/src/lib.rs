//! Small colored logger shared by FInfer Rust services (vLLM-style file:line logs
//! plus a phase/stall watchdog).

use std::fmt;
use std::io::{IsTerminal, Write};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    fn name(&self) -> &'static str {
        match self {
            Level::Debug => "DEBUG",
            Level::Info => "INFO",
            Level::Warn => "WARNING",
            Level::Error => "ERROR",
        }
    }
    fn rank(&self) -> u8 {
        match self {
            Level::Debug => 0,
            Level::Info => 1,
            Level::Warn => 2,
            Level::Error => 3,
        }
    }
    fn color(&self) -> &'static str {
        match self {
            Level::Debug => "\x1b[90m",
            Level::Info => "\x1b[32m",
            Level::Warn => "\x1b[33m",
            Level::Error => "\x1b[31m",
        }
    }
}

struct Config {
    service: String,
    color: bool,
    level: u8,
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static OUTPUT_LOCK: Mutex<()> = Mutex::new(());

fn env_color() -> bool {
    match std::env::var("FINFER_LOG_COLOR")
        .unwrap_or_else(|_| "auto".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "always" | "1" | "true" | "yes" | "on" => true,
        "never" | "0" | "false" | "no" | "off" => false,
        _ => {
            if std::env::var_os("NO_COLOR").is_some() {
                false
            } else {
                std::io::stderr().is_terminal()
            }
        }
    }
}

fn env_level() -> u8 {
    match std::env::var("FINFER_LOG_LEVEL")
        .unwrap_or_else(|_| "INFO".to_string())
        .to_ascii_uppercase()
        .as_str()
    {
        "DEBUG" => 0,
        "WARN" | "WARNING" => 2,
        "ERROR" => 3,
        _ => 1,
    }
}

fn local_timestamp() -> String {
    unsafe {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs() as libc::time_t;
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&secs, &mut tm);
        format!(
            "{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    }
}

fn service_color(service: &str) -> &'static str {
    match service {
        "finfer-serve" => "\x1b[35m",
        "finfer-worker" => "\x1b[36m",
        "finfer-tokenizer" => "\x1b[32m",
        "finfer-frontend" => "\x1b[34m",
        _ => "\x1b[36m",
    }
}

fn short_file(file: &str) -> &str {
    file.rsplit('/').next().unwrap_or(file)
}

pub fn init(service: &str) {
    let config = Config {
        service: service.to_string(),
        color: env_color(),
        level: env_level(),
    };
    let _ = CONFIG.set(config);
    ensure_watchdog();
    crate::log_info!("service={} starting (pid={})", service, std::process::id());
}

fn ensure_watchdog() {
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.set(()).is_err() {
        return;
    }
    let threshold = std::env::var("FINFER_LOG_STALL_SEC")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
        .unwrap_or(10.0);
    let _ = std::thread::Builder::new()
        .name("finfer-log-watchdog".to_string())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_millis(500));
            let Some((name, where_, elapsed, should_warn)) = check_activity(threshold) else {
                continue;
            };
            if should_warn {
                crate::log_warn!(
                    "STALL: phase '{}' has been running for {:.1}s (entered at {})",
                    name, elapsed, where_
                );
            }
        });
}

pub struct Record<'a> {
    pub service: &'a str,
    pub pid: u32,
    pub level: Level,
    pub ts: &'a str,
    pub file: &'a str,
    pub line: u32,
    pub message: &'a str,
    pub color: bool,
}

pub fn format_record(rec: &Record<'_>) -> String {
    let loc = format!("{}:{}", short_file(rec.file), rec.line);
    let prefix = if rec.color {
        format!(
            "{}({} pid={})\x1b[0m {}{}\x1b[0m {} \x1b[90m[{}]\x1b[0m ",
            service_color(rec.service),
            rec.service,
            rec.pid,
            rec.level.color(),
            rec.level.name(),
            rec.ts,
            loc
        )
    } else {
        format!(
            "({} pid={}) {} {} [{}] ",
            rec.service,
            rec.pid,
            rec.level.name(),
            rec.ts,
            loc
        )
    };
    let mut out = String::new();
    for (idx, part) in rec.message.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&prefix);
        out.push_str(part);
    }
    out
}

pub fn log(level: Level, file: &str, line: u32, args: fmt::Arguments<'_>) {
    let config = CONFIG.get();
    let (service, color, min_level) = match config {
        Some(c) => (c.service.as_str(), c.color, c.level),
        None => ("finfer", env_color(), env_level()),
    };
    if level.rank() < min_level {
        return;
    }
    let ts = local_timestamp();
    let message = format!("{}", args);
    let line_out = format_record(&Record {
        service,
        pid: std::process::id(),
        level,
        ts: &ts,
        file,
        line,
        message: &message,
        color,
    });
    let _guard = OUTPUT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "{}", line_out);
    let _ = err.flush();
}


struct Activity {
    name: String,
    where_: String,
    started: Instant,
    watch: bool,
    last_warn: Option<Instant>,
}

static ACTIVITY: Mutex<Option<Activity>> = Mutex::new(None);

pub fn set_activity(file: &str, line: u32, name: impl Into<String>, watch: bool) {
    let mut guard = ACTIVITY.lock().unwrap_or_else(|e| e.into_inner());
    let name = name.into();
    let now = Instant::now();
    let reset = match guard.as_ref() {
        Some(a) => a.name != name || !a.watch,
        None => true,
    };
    if reset {
        *guard = Some(Activity {
            name,
            where_: format!("{}:{}", short_file(file), line),
            started: now,
            watch,
            last_warn: None,
        });
    } else if let Some(a) = guard.as_mut() {
        a.name = name;
        a.where_ = format!("{}:{}", short_file(file), line);
        a.watch = watch;
    }
}

pub fn clear_activity() {
    let mut guard = ACTIVITY.lock().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

fn check_activity(threshold: f64) -> Option<(String, String, f64, bool)> {
    let mut guard = ACTIVITY.lock().unwrap_or_else(|e| e.into_inner());
    let activity = guard.as_mut()?;
    if !activity.watch {
        return None;
    }
    let now = Instant::now();
    let elapsed = now.duration_since(activity.started).as_secs_f64();
    if elapsed < threshold {
        return None;
    }
    let should_warn = match activity.last_warn {
        Some(last) => now.duration_since(last).as_secs_f64() >= threshold,
        None => true,
    };
    if should_warn {
        activity.last_warn = Some(now);
    }
    Some((activity.name.clone(), activity.where_.clone(), elapsed, should_warn))
}

#[macro_export]
macro_rules! log_debug {
    ($($arg:tt)*) => { $crate::log($crate::Level::Debug, file!(), line!(), format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! log_info {
    ($($arg:tt)*) => { $crate::log($crate::Level::Info, file!(), line!(), format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! log_warn {
    ($($arg:tt)*) => { $crate::log($crate::Level::Warn, file!(), line!(), format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! log_error {
    ($($arg:tt)*) => { $crate::log($crate::Level::Error, file!(), line!(), format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! activity {
    ($($arg:tt)*) => { $crate::set_activity(file!(), line!(), format!($($arg)*), true) };
}
#[macro_export]
macro_rules! idle_activity {
    () => { $crate::clear_activity() };
}

#[cfg(test)]
mod tests {
    use super::{format_record, Level, Record};

    #[test]
    fn plain_single_line_matches_vllm_format() {
        let out = format_record(&Record {
            service: "finfer-frontend",
            pid: 123,
            level: Level::Info,
            ts: "12-15 18:35:01",
            file: "crates/finfer-frontend/src/server.rs",
            line: 42,
            message: "hello",
            color: false,
        });
        assert_eq!(
            out,
            "(finfer-frontend pid=123) INFO 12-15 18:35:01 [server.rs:42] hello"
        );
    }

    #[test]
    fn plain_multiline_prefixes_every_line() {
        let out = format_record(&Record {
            service: "finfer-tokenizer",
            pid: 456,
            level: Level::Warn,
            ts: "12-15 18:35:01",
            file: "src/main.rs",
            line: 10,
            message: "first line\nsecond line",
            color: false,
        });
        assert_eq!(
            out,
            "(finfer-tokenizer pid=456) WARNING 12-15 18:35:01 [main.rs:10] first line\n\
             (finfer-tokenizer pid=456) WARNING 12-15 18:35:01 [main.rs:10] second line"
        );
    }

    #[test]
    fn colored_format_uses_ansi_and_vllm_layout() {
        let out = format_record(&Record {
            service: "finfer-frontend",
            pid: 789,
            level: Level::Error,
            ts: "12-15 18:35:01",
            file: "server.rs",
            line: 99,
            message: "boom",
            color: true,
        });
        assert!(out.contains("\x1b[34m(finfer-frontend pid=789)\x1b[0m"));
        assert!(out.contains("\x1b[31mERROR\x1b[0m 12-15 18:35:01 \x1b[90m[server.rs:99]\x1b[0m boom"));
        assert!(!out.contains("[12-15"));
        assert!(!out.contains("[ERROR]"));
    }
}
