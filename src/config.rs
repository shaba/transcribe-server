use std::io::BufRead;
use std::path::PathBuf;

use crate::chunk::params::VadParameters;

/// Who owns the listener for on-demand inference.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerMode {
    Supervised,
    Direct,
}

/// Command-line configuration, whisper.cpp/llama.cpp flag style.
#[derive(clap::Parser, Clone)]
#[command(name = "transcribe-server", version, about)]
pub struct Config {
    /// Address to bind the HTTP server to
    #[arg(long, default_value = "127.0.0.1", env = "TRANSCRIBE_HOST")]
    pub host: String,

    /// Port to listen on
    #[arg(long, default_value_t = 8010, env = "TRANSCRIBE_PORT")]
    pub port: u16,

    /// Model to serve: "alias=path" or "path" (repeatable)
    #[arg(short = 'm', long, env = "TRANSCRIBE_MODEL")]
    pub model: Vec<String>,

    /// Number of CPU threads for inference
    #[arg(short = 't', long, env = "TRANSCRIBE_THREADS")]
    pub threads: Option<usize>,

    /// Max number of transcriptions processed in parallel
    #[arg(
        long,
        default_value_t = 1,
        env = "TRANSCRIBE_PARALLEL",
        value_parser = at_least_one
    )]
    pub parallel: usize,

    /// API key required in the Authorization header (repeatable)
    #[arg(long, env = "TRANSCRIBE_API_KEY")]
    pub api_key: Vec<String>,

    /// Allow API keys passed inline via --api-key/TRANSCRIBE_API_KEY, which are
    /// visible in process arguments and the environment
    #[arg(long, env = "TRANSCRIBE_ALLOW_INLINE_API_KEY")]
    pub allow_inline_api_key: bool,

    /// File with API keys, one per line
    #[arg(long, env = "TRANSCRIBE_API_KEY_FILE")]
    pub api_key_file: Option<PathBuf>,

    /// Default transcription language (default: auto-detect)
    #[arg(long, env = "TRANSCRIBE_LANGUAGE")]
    pub language: Option<String>,

    /// Max chunk length in seconds for long-form audio
    #[arg(
        long,
        default_value_t = 25.0,
        env = "TRANSCRIBE_CHUNK_MAX_SEC",
        value_parser = positive_f32
    )]
    pub chunk_max_sec: f32,

    /// Commit window in seconds for WebSocket streaming; capped by --chunk-max-sec
    #[arg(
        long,
        default_value_t = 5.0,
        env = "TRANSCRIBE_STREAM_WINDOW_SEC",
        value_parser = positive_f32
    )]
    pub stream_window_sec: f32,

    /// Interval in seconds between tentative WebSocket hypotheses
    #[arg(
        long,
        default_value_t = 1.0,
        env = "TRANSCRIBE_STREAM_HOP_SEC",
        value_parser = positive_f32
    )]
    pub stream_hop_sec: f32,

    /// Energy VAD threshold for chunk splitting
    #[arg(long, default_value_t = 0.01, env = "TRANSCRIBE_VAD_THRESHOLD")]
    pub vad_threshold: f32,

    /// VAD model (Silero); audio without speech is then not transcribed
    #[arg(long, env = "TRANSCRIBE_VAD_MODEL")]
    pub vad_model: Option<PathBuf>,

    /// Silero speech probability threshold
    #[arg(
        long,
        default_value_t = 0.5,
        env = "TRANSCRIBE_SILERO_THRESHOLD",
        value_parser = silero_threshold
    )]
    pub silero_threshold: f64,

    /// Minimum Silero threshold allowed in a per-request override
    #[arg(
        long,
        default_value_t = 0.01,
        env = "TRANSCRIBE_SILERO_MIN_OVERRIDE_THRESHOLD",
        value_parser = silero_threshold
    )]
    pub silero_min_override_threshold: f64,

    /// Allow per-request VAD mode and parameter overrides: on|off
    #[arg(
        long,
        default_value_t = true,
        env = "TRANSCRIBE_VAD_OVERRIDES",
        value_parser = toggle,
        action = clap::ArgAction::Set
    )]
    pub vad_overrides: bool,

    /// Silero negative threshold, -1 uses the automatic value
    #[arg(
        long,
        default_value_t = -1.0,
        env = "TRANSCRIBE_SILERO_NEG_THRESHOLD",
        value_parser = silero_neg_threshold
    )]
    pub silero_neg_threshold: f64,

    /// Minimum Silero speech duration in milliseconds
    #[arg(
        long,
        default_value_t = 250,
        env = "TRANSCRIBE_SILERO_MIN_SPEECH_MS",
        value_parser = nonnegative_i32
    )]
    pub silero_min_speech_ms: i32,

    /// Minimum Silero silence duration in milliseconds
    #[arg(
        long,
        default_value_t = 100,
        env = "TRANSCRIBE_SILERO_MIN_SILENCE_MS",
        value_parser = nonnegative_i32
    )]
    pub silero_min_silence_ms: i32,

    /// Silero speech padding in milliseconds; less can remove pauses and change transcript text
    #[arg(
        long,
        default_value_t = 1000,
        env = "TRANSCRIBE_SILERO_SPEECH_PAD_MS",
        value_parser = nonnegative_i32
    )]
    pub silero_speech_pad_ms: i32,

    /// Maximum Silero speech duration in milliseconds, 0 means unlimited
    #[arg(
        long,
        default_value_t = 0,
        env = "TRANSCRIBE_SILERO_MAX_SPEECH_MS",
        value_parser = nonnegative_i32
    )]
    pub silero_max_speech_ms: i32,

    /// Max upload size in megabytes
    // 256 MB is ~2 h of 16 kHz mono 16-bit WAV (an hour is ~110 MB), which is
    // the bulkiest input a meeting recorder hands over; compressed containers
    // of the same length are an order of magnitude smaller. The limit is also
    // the memory guard: a request body is buffered whole (see README).
    #[arg(long, default_value_t = 256, env = "TRANSCRIBE_MAX_UPLOAD_MB")]
    pub max_upload_mb: usize,

    /// Punctuation and capitalization: on|off (default: model family default)
    #[arg(long, env = "TRANSCRIBE_PNC", value_parser = toggle)]
    pub pnc: Option<bool>,

    /// Inverse text normalization ("twenty five" -> "25"): on|off
    #[arg(long, env = "TRANSCRIBE_ITN", value_parser = toggle)]
    pub itn: Option<bool>,

    /// Disable GPU inference
    #[arg(long, env = "TRANSCRIBE_NO_GPU")]
    pub no_gpu: bool,

    /// Copy model weights into memory instead of memory-mapping the file
    #[arg(long)]
    pub no_mmap: bool,

    /// Select an exact compute device by registry index (see --list-devices).
    // Indices come from transcribe-cpp's process-local device registry, which
    // is only populated after backend registration; unset keeps today's
    // automatic backend policy (Backend::Auto, or Backend::Cpu with --no-gpu).
    //
    // Deliberately the one flag with no environment variable: the registry is
    // rebuilt per process and per backend build, so an index that persists in
    // an env file outlives its meaning and would silently bind a model to a
    // device nobody chose.
    #[arg(long)]
    pub device: Option<usize>,

    /// Print the enumerated compute devices and exit, without loading a model
    #[arg(long)]
    pub list_devices: bool,

    /// Inference engine to use
    // Hidden alternative value "fake" (test engine) is accepted but not advertised.
    #[arg(long, default_value = "transcribe", env = "TRANSCRIBE_ENGINE")]
    pub engine: String,

    /// On-demand launch mode (Unix): supervised or direct; defaults to supervised when an idle policy is specified
    #[arg(long, value_enum, env = "TRANSCRIBE_WORKER_MODE")]
    pub worker_mode: Option<WorkerMode>,

    /// Default idle seconds before the worker exits (0 disables idle exit)
    #[arg(long, env = "TRANSCRIBE_IDLE_TIMEOUT")]
    pub idle_timeout: Option<u64>,

    /// Override idle seconds before exit with models loaded (0 disables)
    #[arg(long, env = "TRANSCRIBE_IDLE_TIMEOUT_LOADED")]
    pub idle_timeout_loaded: Option<u64>,

    /// Override idle seconds before exit with no models loaded (0 disables)
    #[arg(long, env = "TRANSCRIBE_IDLE_TIMEOUT_UNLOADED")]
    pub idle_timeout_unloaded: Option<u64>,

    /// Verbose logging
    #[arg(short = 'v', long, env = "TRANSCRIBE_VERBOSE")]
    pub verbose: bool,

    /// Include backend and model ids in the unauthenticated /health response
    #[arg(long, env = "TRANSCRIBE_HEALTH_DETAILS")]
    pub health_details: bool,
}

/// Debug that never prints key material. A derived `Debug` would put the keys
/// verbatim into any future `tracing::debug!(?cfg)` line; this prints only how
/// many keys were configured.
impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct Redacted(usize);
        impl std::fmt::Debug for Redacted {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "<{} keys redacted>", self.0)
            }
        }
        f.debug_struct("Config")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("model", &self.model)
            .field("threads", &self.threads)
            .field("parallel", &self.parallel)
            .field("api_key", &Redacted(self.api_key.len()))
            .field("api_key_file", &self.api_key_file)
            .field("allow_inline_api_key", &self.allow_inline_api_key)
            .field("language", &self.language)
            .field("chunk_max_sec", &self.chunk_max_sec)
            .field("stream_window_sec", &self.stream_window_sec)
            .field("stream_hop_sec", &self.stream_hop_sec)
            .field("vad_threshold", &self.vad_threshold)
            .field("vad_model", &self.vad_model)
            .field("silero_threshold", &self.silero_threshold)
            .field(
                "silero_min_override_threshold",
                &self.silero_min_override_threshold,
            )
            .field("vad_overrides", &self.vad_overrides)
            .field("silero_neg_threshold", &self.silero_neg_threshold)
            .field("silero_min_speech_ms", &self.silero_min_speech_ms)
            .field("silero_min_silence_ms", &self.silero_min_silence_ms)
            .field("silero_speech_pad_ms", &self.silero_speech_pad_ms)
            .field("silero_max_speech_ms", &self.silero_max_speech_ms)
            .field("max_upload_mb", &self.max_upload_mb)
            .field("pnc", &self.pnc)
            .field("itn", &self.itn)
            .field("no_gpu", &self.no_gpu)
            .field("no_mmap", &self.no_mmap)
            .field("device", &self.device)
            .field("list_devices", &self.list_devices)
            .field("engine", &self.engine)
            .field("worker_mode", &self.worker_mode)
            .field("idle_timeout", &self.idle_timeout)
            .field("idle_timeout_loaded", &self.idle_timeout_loaded)
            .field("idle_timeout_unloaded", &self.idle_timeout_unloaded)
            .field("verbose", &self.verbose)
            .field("health_details", &self.health_details)
            .finish()
    }
}

fn at_least_one(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("invalid number: {s}"))?;
    if v >= 1 {
        Ok(v)
    } else {
        Err("must be at least 1".to_string())
    }
}

/// The one spelling of a boolean knob in this server: the CLI value parser
/// and the equivalent request fields share it, so `--pnc off` and
/// `-F pnc=off` accept exactly the same words.
pub fn toggle(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        other => Err(format!("expected on or off, got: {other}")),
    }
}

fn positive_f32(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("invalid number: {s}"))?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err("must be greater than 0".to_string())
    }
}

fn silero_threshold(s: &str) -> Result<f64, String> {
    let value: f64 = s.parse().map_err(|_| format!("invalid number: {s}"))?;
    if value.is_finite() && value > 0.0 && value <= 1.0 {
        Ok(value)
    } else {
        Err("must be greater than 0 and at most 1".to_string())
    }
}

fn silero_neg_threshold(s: &str) -> Result<f64, String> {
    let normalized = s.trim().to_ascii_lowercase();
    if matches!(normalized.as_str(), "auto" | "none" | "-1") {
        return Ok(-1.0);
    }
    let value: f64 = s.parse().map_err(|_| format!("invalid number: {s}"))?;
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("must be -1, auto, none, or between 0 and 1".to_string())
    }
}

fn nonnegative_i32(s: &str) -> Result<i32, String> {
    let value: i32 = s.parse().map_err(|_| format!("invalid integer: {s}"))?;
    if value >= 0 {
        Ok(value)
    } else {
        Err("must be at least 0".to_string())
    }
}

/// A model to load: user-facing alias plus path to the model file.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub alias: String,
    pub path: PathBuf,
}

impl Config {
    pub fn vad_parameters(&self) -> Result<VadParameters, String> {
        VadParameters {
            threshold: self.silero_threshold,
            neg_threshold: self.silero_neg_threshold,
            min_speech_ms: self.silero_min_speech_ms,
            min_silence_ms: self.silero_min_silence_ms,
            speech_pad_ms: self.silero_speech_pad_ms,
            max_speech_ms: self.silero_max_speech_ms,
        }
        .validate()
    }

    /// With no worker options the server retains its eager, single-process behavior.
    pub fn on_demand_mode(&self) -> Option<WorkerMode> {
        self.worker_mode.or_else(|| {
            [
                self.idle_timeout,
                self.idle_timeout_loaded,
                self.idle_timeout_unloaded,
            ]
            .iter()
            .any(Option::is_some)
            .then_some(WorkerMode::Supervised)
        })
    }

    pub fn idle_seconds(&self, loaded: bool) -> u64 {
        let specific = if loaded {
            self.idle_timeout_loaded
        } else {
            self.idle_timeout_unloaded
        };
        specific.or(self.idle_timeout).unwrap_or(0)
    }

    /// Parse `--model` values: "alias=path" keeps the alias,
    /// a bare "path" uses the file stem as the alias.
    pub fn model_specs(&self) -> Vec<ModelSpec> {
        self.model
            .iter()
            .map(|m| match m.split_once('=') {
                Some((alias, path)) => ModelSpec {
                    alias: alias.to_string(),
                    path: PathBuf::from(path),
                },
                None => {
                    let path = PathBuf::from(m);
                    let alias = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| m.clone());
                    ModelSpec { alias, path }
                }
            })
            .collect()
    }

    /// All API keys: `--api-key` flags plus lines from `--api-key-file`,
    /// trimmed, empty lines skipped.
    ///
    /// Inline keys are refused unless `--allow-inline-api-key` is set: argv and
    /// the environment are readable by other processes of the same user, so a
    /// key file (or a systemd credential) is the safe channel.
    pub fn all_api_keys(&self) -> std::io::Result<Vec<String>> {
        if !self.api_key.is_empty() && !self.allow_inline_api_key {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "inline API keys are disabled: --api-key and TRANSCRIBE_API_KEY are \
                 visible in process arguments and the environment; use --api-key-file \
                 or a systemd credential, or pass --allow-inline-api-key to accept it",
            ));
        }
        let mut keys = self.api_key.clone();
        if let Some(path) = &self.api_key_file {
            let file = std::fs::File::open(path)?;
            for line in std::io::BufReader::new(file).lines() {
                let line = line?;
                let key = line.trim();
                if !key.is_empty() {
                    keys.push(key.to_string());
                }
            }
        }
        Ok(keys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::io::Write;
    use std::sync::Mutex;

    /// Tests that read process-global environment variables (through config
    /// parsing) or mutate them share this lock, because Rust runs tests in
    /// parallel threads.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Parse a config while holding the environment lock, for tests that do
    /// not mutate the environment themselves.
    fn parse_config<I, T>(args: I) -> Result<Config, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let _guard = ENV_LOCK.lock().unwrap();
        Config::try_parse_from(args)
    }

    #[test]
    fn defaults() {
        let cfg = parse_config(["ts"]).unwrap();
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 8010);
        assert_eq!(cfg.parallel, 1);
        assert_eq!(cfg.chunk_max_sec, 25.0);
        assert_eq!(cfg.vad_threshold, 0.01);
        assert_eq!(cfg.silero_threshold, 0.5);
        assert_eq!(cfg.silero_min_override_threshold, 0.01);
        assert!(cfg.vad_overrides);
        assert_eq!(cfg.silero_neg_threshold, -1.0);
        assert_eq!(cfg.silero_min_speech_ms, 250);
        assert_eq!(cfg.silero_min_silence_ms, 100);
        assert_eq!(cfg.silero_speech_pad_ms, 1000);
        assert_eq!(cfg.silero_max_speech_ms, 0);
        assert_eq!(cfg.vad_parameters().unwrap(), VadParameters::default());
        assert_eq!(cfg.max_upload_mb, 256);
        assert_eq!(cfg.engine, "transcribe");
        assert!(cfg.model.is_empty());
        assert!(cfg.threads.is_none());
        assert!(cfg.api_key.is_empty());
        assert!(!cfg.allow_inline_api_key);
        assert!(cfg.api_key_file.is_none());
        assert!(!cfg.health_details);
        assert!(cfg.language.is_none());
        assert!(!cfg.no_gpu);
        assert!(!cfg.no_mmap);
        assert!(!cfg.verbose);
        assert!(cfg.pnc.is_none());
        assert!(cfg.itn.is_none());
        assert!(cfg.device.is_none());
        assert!(!cfg.list_devices);
    }

    #[test]
    fn idle_policy_resolution() {
        for (args, unloaded, loaded) in [
            (vec!["--idle-timeout", "300"], 300, 300),
            (vec!["--idle-timeout-loaded", "300"], 0, 300),
            (
                vec!["--idle-timeout", "300", "--idle-timeout-unloaded", "0"],
                0,
                300,
            ),
            (
                vec!["--idle-timeout-loaded", "0", "--idle-timeout", "15"],
                15,
                0,
            ),
            (
                vec!["--idle-timeout-unloaded", "7", "--idle-timeout-loaded", "9"],
                7,
                9,
            ),
            (vec!["--idle-timeout", "0"], 0, 0),
        ] {
            let cfg = parse_config(std::iter::once("ts").chain(args)).unwrap();
            assert_eq!(cfg.on_demand_mode(), Some(WorkerMode::Supervised));
            assert_eq!(
                (cfg.idle_seconds(false), cfg.idle_seconds(true)),
                (unloaded, loaded)
            );
        }
        assert_eq!(parse_config(["ts"]).unwrap().on_demand_mode(), None);
    }

    #[test]
    fn toggles_accept_on_off_spellings_and_reject_the_rest() {
        for (text, expected) in [
            ("on", true),
            ("ON", true),
            ("true", true),
            ("1", true),
            ("yes", true),
            ("off", false),
            ("false", false),
            ("0", false),
            ("no", false),
        ] {
            assert_eq!(toggle(text), Ok(expected), "{text}");
        }
        assert!(toggle("maybe").is_err());
        assert!(toggle("").is_err());
    }

    #[test]
    fn pnc_and_itn_are_tri_state_on_the_command_line() {
        let cfg = parse_config(["ts", "--pnc", "off", "--itn", "on"]).unwrap();
        assert_eq!(cfg.pnc, Some(false));
        assert_eq!(cfg.itn, Some(true));
        let err = parse_config(["ts", "--pnc", "maybe"]).unwrap_err();
        assert!(err.to_string().contains("expected on or off"), "{err}");
    }

    #[test]
    fn silero_cli_parameters_parse() {
        let cfg = parse_config([
            "ts",
            "--silero-threshold",
            "0.6",
            "--silero-min-override-threshold",
            "0.2",
            "--silero-neg-threshold",
            "auto",
            "--silero-min-speech-ms",
            "300",
            "--silero-min-silence-ms",
            "150",
            "--silero-speech-pad-ms",
            "50",
            "--silero-max-speech-ms",
            "5000",
        ])
        .unwrap();
        assert_eq!(cfg.silero_threshold, 0.6);
        assert_eq!(cfg.silero_min_override_threshold, 0.2);
        assert_eq!(cfg.silero_neg_threshold, -1.0);
        assert_eq!(cfg.silero_min_speech_ms, 300);
        assert_eq!(cfg.silero_min_silence_ms, 150);
        assert_eq!(cfg.silero_speech_pad_ms, 50);
        assert_eq!(cfg.silero_max_speech_ms, 5000);

        assert!(parse_config(["ts", "--silero-threshold", "0"]).is_err());
        assert!(parse_config(["ts", "--silero-min-override-threshold", "0"]).is_err());
        assert!(parse_config(["ts", "--silero-min-speech-ms", "-1"]).is_err());
    }

    #[test]
    fn vad_overrides_flag_parses_on_off() {
        let cfg = parse_config(["ts", "--vad-overrides", "off"]).unwrap();
        assert!(!cfg.vad_overrides);
        let cfg = parse_config(["ts", "--vad-overrides", "on"]).unwrap();
        assert!(cfg.vad_overrides);
        assert!(parse_config(["ts", "--vad-overrides", "maybe"]).is_err());
    }

    #[test]
    fn silero_env_parameters_parse() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe {
            std::env::set_var("TRANSCRIBE_SILERO_THRESHOLD", "0.65");
            std::env::set_var("TRANSCRIBE_SILERO_MIN_OVERRIDE_THRESHOLD", "0.05");
            std::env::set_var("TRANSCRIBE_VAD_OVERRIDES", "off");
            std::env::set_var("TRANSCRIBE_SILERO_NEG_THRESHOLD", "0.45");
            std::env::set_var("TRANSCRIBE_SILERO_MIN_SPEECH_MS", "275");
            std::env::set_var("TRANSCRIBE_SILERO_MIN_SILENCE_MS", "125");
            std::env::set_var("TRANSCRIBE_SILERO_SPEECH_PAD_MS", "40");
            std::env::set_var("TRANSCRIBE_SILERO_MAX_SPEECH_MS", "4500");
        }
        let cfg = Config::try_parse_from(["ts"]).unwrap();
        unsafe {
            std::env::remove_var("TRANSCRIBE_SILERO_THRESHOLD");
            std::env::remove_var("TRANSCRIBE_SILERO_MIN_OVERRIDE_THRESHOLD");
            std::env::remove_var("TRANSCRIBE_VAD_OVERRIDES");
            std::env::remove_var("TRANSCRIBE_SILERO_NEG_THRESHOLD");
            std::env::remove_var("TRANSCRIBE_SILERO_MIN_SPEECH_MS");
            std::env::remove_var("TRANSCRIBE_SILERO_MIN_SILENCE_MS");
            std::env::remove_var("TRANSCRIBE_SILERO_SPEECH_PAD_MS");
            std::env::remove_var("TRANSCRIBE_SILERO_MAX_SPEECH_MS");
        }
        assert_eq!(cfg.silero_threshold, 0.65);
        assert_eq!(cfg.silero_min_override_threshold, 0.05);
        assert!(!cfg.vad_overrides);
        assert_eq!(cfg.silero_neg_threshold, 0.45);
        assert_eq!(cfg.silero_min_speech_ms, 275);
        assert_eq!(cfg.silero_min_silence_ms, 125);
        assert_eq!(cfg.silero_speech_pad_ms, 40);
        assert_eq!(cfg.silero_max_speech_ms, 4500);
    }

    /// Registry indices are process-local, so --device must stay a flag: an
    /// env var invites it into the env files the systemd unit reads.
    #[test]
    fn device_flag_parses_index_and_has_no_env_var() {
        let _guard = ENV_LOCK.lock().unwrap();
        let cfg = Config::try_parse_from(["ts", "--device", "1"]).unwrap();
        assert_eq!(cfg.device, Some(1));
        unsafe { std::env::set_var("TRANSCRIBE_DEVICE", "3") };
        let cfg = Config::try_parse_from(["ts"]).unwrap();
        unsafe { std::env::remove_var("TRANSCRIBE_DEVICE") };
        assert!(
            cfg.device.is_none(),
            "--device must not read the environment"
        );

        let cfg = Config::try_parse_from(["ts", "--list-devices"]).unwrap();
        assert!(cfg.list_devices);
        // --list-devices must not require -m: no model is fine at parse time.
        assert!(cfg.model.is_empty());
    }

    /// The limit is there to bound memory, but it must not reject the
    /// workload the server exists for. One hour of the bulkiest input we
    /// accept -- 16 kHz mono 16-bit WAV, what a conference recorder hands
    /// over -- is about 110 MiB, so anything at or below that is too small
    /// to be a sane default.
    #[test]
    fn default_upload_limit_covers_an_hour_of_raw_wav() {
        let hour_mib = 16_000 * 2 * 3600 / (1024 * 1024);
        let cfg = parse_config(["ts"]).unwrap();
        assert!(
            cfg.max_upload_mb > hour_mib,
            "default limit {} MB does not fit an hour of 16 kHz mono WAV ({hour_mib} MB)",
            cfg.max_upload_mb
        );
    }

    #[test]
    fn parallel_zero_is_rejected() {
        let err = parse_config(["ts", "--parallel", "0"]).unwrap_err();
        assert!(err.to_string().contains("must be at least 1"), "{err}");
        assert!(parse_config(["ts", "--parallel", "1"]).is_ok());
    }

    #[test]
    fn chunk_max_sec_must_be_positive() {
        for bad in ["0", "-1.5", "nan"] {
            let arg = format!("--chunk-max-sec={bad}");
            let err = parse_config(["ts", &arg]).unwrap_err();
            assert!(err.to_string().contains("must be greater than 0"), "{err}");
        }
        assert!(parse_config(["ts", "--chunk-max-sec", "0.5"]).is_ok());
    }

    #[test]
    fn model_specs_alias_and_stem() {
        let cfg = parse_config(["ts", "-m", "ru=/x/g.gguf", "-m", "/y/whisper.gguf"]).unwrap();
        let specs = cfg.model_specs();
        let aliases: Vec<&str> = specs.iter().map(|s| s.alias.as_str()).collect();
        assert_eq!(aliases, ["ru", "whisper"]);
        assert_eq!(specs[0].path, std::path::PathBuf::from("/x/g.gguf"));
        assert_eq!(specs[1].path, std::path::PathBuf::from("/y/whisper.gguf"));
    }

    #[test]
    fn all_api_keys_merges_flags_and_file() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "k2").unwrap();
        writeln!(file, "  k3  ").unwrap();
        writeln!(file).unwrap();
        let cfg = parse_config([
            "ts",
            "--api-key",
            "k1",
            "--allow-inline-api-key",
            "--api-key-file",
            file.path().to_str().unwrap(),
        ])
        .unwrap();
        let keys = cfg.all_api_keys().unwrap();
        assert_eq!(keys, ["k1", "k2", "k3"]);
    }

    #[test]
    fn all_api_keys_without_file() {
        let cfg = parse_config(["ts", "--api-key", "k1", "--allow-inline-api-key"]).unwrap();
        assert_eq!(cfg.all_api_keys().unwrap(), ["k1"]);
    }

    #[test]
    fn inline_api_key_requires_opt_in() {
        let cfg = parse_config(["ts", "--api-key", "secret"]).unwrap();
        let err = cfg.all_api_keys().expect_err("inline keys must be refused");
        assert!(err.to_string().contains("--api-key-file"), "{err}");
    }

    #[test]
    fn key_file_needs_no_opt_in() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "from-file").unwrap();
        let cfg = parse_config(["ts", "--api-key-file", file.path().to_str().unwrap()]).unwrap();
        assert_eq!(cfg.all_api_keys().unwrap(), ["from-file"]);
    }

    #[test]
    fn debug_never_prints_key_material() {
        let cfg = parse_config([
            "ts",
            "--api-key",
            "super-secret-key",
            "--allow-inline-api-key",
        ])
        .unwrap();
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("super-secret-key"), "{rendered}");
        assert!(rendered.contains("1 keys redacted"), "{rendered}");
    }
}
