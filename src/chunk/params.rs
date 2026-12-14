#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VadMode {
    #[default]
    Energy,
    Silero,
}

const MAX_VAD_DURATION_MS: i32 = 60_000;

impl VadMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "energy" => Ok(Self::Energy),
            "silero" => Ok(Self::Silero),
            other => Err(format!(
                "unknown vad mode: {} (expected energy or silero)",
                truncate_for_error(other)
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadParameters {
    pub threshold: f64,
    pub neg_threshold: f64,
    pub min_speech_ms: i32,
    pub min_silence_ms: i32,
    pub speech_pad_ms: i32,
    pub max_speech_ms: i32,
}

impl Default for VadParameters {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: -1.0,
            min_speech_ms: 250,
            min_silence_ms: 100,
            speech_pad_ms: 1000,
            max_speech_ms: 0,
        }
    }
}

impl VadParameters {
    pub fn validate(self) -> Result<Self, String> {
        if !self.threshold.is_finite() || !(0.0 < self.threshold && self.threshold <= 1.0) {
            return Err("threshold must be greater than 0 and at most 1".to_string());
        }
        if !self.neg_threshold.is_finite() {
            return Err("neg_threshold must be a finite number or -1".to_string());
        }
        if self.neg_threshold != -1.0
            && !(0.0 <= self.neg_threshold && self.neg_threshold <= self.threshold)
        {
            return Err("neg_threshold must be -1 or between 0 and the threshold".to_string());
        }
        for (name, value) in [
            ("min_speech_ms", self.min_speech_ms),
            ("min_silence_ms", self.min_silence_ms),
            ("speech_pad_ms", self.speech_pad_ms),
            ("max_speech_ms", self.max_speech_ms),
        ] {
            if value < 0 {
                return Err(format!("{name} must be at least 0"));
            }
            if value > MAX_VAD_DURATION_MS {
                return Err(format!("{name} must be at most {MAX_VAD_DURATION_MS} ms"));
            }
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VadOverrides {
    pub threshold: Option<f64>,
    pub neg_threshold: Option<f64>,
    pub min_speech_ms: Option<i32>,
    pub min_silence_ms: Option<i32>,
    pub speech_pad_ms: Option<i32>,
    pub max_speech_ms: Option<i32>,
}

impl VadOverrides {
    pub fn parse_field(&mut self, name: &str, value: &str) -> Result<(), String> {
        match name {
            "threshold" => self.threshold = Some(parse_f64(name, value)?),
            "neg_threshold" => {
                let normalized = value.trim().to_ascii_lowercase();
                self.neg_threshold =
                    Some(if matches!(normalized.as_str(), "auto" | "none" | "-1") {
                        -1.0
                    } else {
                        parse_f64(name, value)?
                    });
            }
            "min_speech_ms" => self.min_speech_ms = Some(parse_i32(name, value)?),
            "min_silence_ms" => self.min_silence_ms = Some(parse_i32(name, value)?),
            "speech_pad_ms" => self.speech_pad_ms = Some(parse_i32(name, value)?),
            "max_speech_ms" => self.max_speech_ms = Some(parse_i32(name, value)?),
            other => return Err(format!("unknown vad key: {}", truncate_for_error(other))),
        }
        Ok(())
    }

    pub fn apply(self, defaults: VadParameters) -> Result<VadParameters, String> {
        let mut resolved = defaults;
        if let Some(value) = self.threshold {
            resolved.threshold = value;
        }
        if let Some(value) = self.neg_threshold {
            resolved.neg_threshold = value;
        }
        if let Some(value) = self.min_speech_ms {
            resolved.min_speech_ms = value;
        }
        if let Some(value) = self.min_silence_ms {
            resolved.min_silence_ms = value;
        }
        if let Some(value) = self.speech_pad_ms {
            resolved.speech_pad_ms = value;
        }
        if let Some(value) = self.max_speech_ms {
            resolved.max_speech_ms = value;
        }
        resolved.validate()
    }
}

/// Shorten a client-controlled string before it is reflected into an error
/// body: multipart field names and values have no length cap of their own.
pub(crate) fn truncate_for_error(name: &str) -> String {
    const MAX_CHARS: usize = 64;

    let mut chars = name.chars();
    let mut short_name = chars.by_ref().take(MAX_CHARS).collect::<String>();
    if chars.next().is_some() {
        short_name.push_str("...");
    }
    short_name
}

fn parse_f64(name: &str, value: &str) -> Result<f64, String> {
    value
        .trim()
        .parse()
        .map_err(|_| format!("{name} must be a number"))
}

fn parse_i32(name: &str, value: &str) -> Result<i32, String> {
    value
        .trim()
        .parse()
        .map_err(|_| format!("{name} must be an integer"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The server keeps 1000 ms padding even though native `VadOptions` defaults
    /// to 30 ms: lower padding can drop pauses and change transcript text.
    #[test]
    fn defaults_match_server_defaults() {
        assert_eq!(
            VadParameters::default(),
            VadParameters {
                threshold: 0.5,
                neg_threshold: -1.0,
                min_speech_ms: 250,
                min_silence_ms: 100,
                speech_pad_ms: 1000,
                max_speech_ms: 0,
            }
        );
    }

    #[test]
    fn overrides_merge_and_validate() {
        let resolved = VadOverrides {
            threshold: Some(0.6),
            neg_threshold: Some(0.45),
            speech_pad_ms: Some(50),
            ..VadOverrides::default()
        }
        .apply(VadParameters::default())
        .unwrap();
        assert_eq!(resolved.threshold, 0.6);
        assert_eq!(resolved.neg_threshold, 0.45);
        assert_eq!(resolved.speech_pad_ms, 50);
    }

    #[test]
    fn rejects_invalid_values() {
        assert!(
            VadOverrides {
                threshold: Some(0.0),
                ..VadOverrides::default()
            }
            .apply(VadParameters::default())
            .is_err()
        );
        assert!(
            VadOverrides {
                neg_threshold: Some(0.8),
                threshold: Some(0.6),
                ..VadOverrides::default()
            }
            .apply(VadParameters::default())
            .is_err()
        );
        assert!(
            VadOverrides {
                min_speech_ms: Some(-1),
                ..VadOverrides::default()
            }
            .apply(VadParameters::default())
            .is_err()
        );
    }

    #[test]
    fn millisecond_values_are_bounded() {
        let defaults = VadParameters::default();
        for parameters in [
            VadParameters {
                min_speech_ms: 60_001,
                ..defaults
            },
            VadParameters {
                min_silence_ms: 60_001,
                ..defaults
            },
            VadParameters {
                speech_pad_ms: 60_001,
                ..defaults
            },
            VadParameters {
                max_speech_ms: 60_001,
                ..defaults
            },
        ] {
            assert!(parameters.validate().is_err(), "{parameters:?}");
        }
        assert!(
            VadParameters {
                min_speech_ms: 60_000,
                min_silence_ms: 60_000,
                speech_pad_ms: 60_000,
                max_speech_ms: 60_000,
                ..defaults
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn reflected_field_names_are_truncated() {
        assert_eq!(truncate_for_error(&"x".repeat(100)).len(), 67);
        assert_eq!(truncate_for_error("short"), "short");
    }

    #[test]
    fn bracket_fields_parse_direct_strings() {
        let mut overrides = VadOverrides::default();
        overrides.parse_field("threshold", "0.6").unwrap();
        overrides.parse_field("neg_threshold", "auto").unwrap();
        overrides.parse_field("min_speech_ms", "300").unwrap();
        assert_eq!(overrides.threshold, Some(0.6));
        assert_eq!(overrides.neg_threshold, Some(-1.0));
        assert_eq!(overrides.min_speech_ms, Some(300));
        assert!(overrides.parse_field("unknown", "1").is_err());
    }
}
