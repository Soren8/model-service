use std::{
    collections::{BTreeMap, HashSet},
    net::SocketAddr,
    path::{Path, PathBuf},
};

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    pub gpu: GpuConfig,
    #[serde(default)]
    pub engines: BTreeMap<String, EngineConfig>,
    #[serde(default)]
    pub models: Vec<ModelConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ServerConfig {
    pub listen: SocketAddr,
    pub idle_unload_secs: u64,
    pub load_timeout_secs: u64,
    pub stop_grace_secs: u64,
    pub engine_port_range: [u16; 2],
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: SocketAddr::from(([0, 0, 0, 0], 8080)),
            idle_unload_secs: 1800,
            load_timeout_secs: 300,
            stop_grace_secs: 10,
            engine_port_range: [18100, 18199],
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuConfig {
    pub vram_budget_mib: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    pub command: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "default_listen_args")]
    pub listen_args: Vec<String>,
    #[serde(default = "default_health_path")]
    pub health_path: String,
}

fn default_listen_args() -> Vec<String> {
    ["--host", "127.0.0.1", "--port", "{port}"]
        .map(String::from)
        .to_vec()
}

fn default_health_path() -> String {
    "/health".to_string()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub id: String,
    pub engine: String,
    #[serde(default)]
    pub args: Vec<String>,
    pub vram_mib: u64,
    pub idle_unload_secs: Option<u64>,
    /// Other names requests may use for this model. The request body reaches
    /// the engine unchanged, so the engine must accept them too.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Set on top of the engine's `env`.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid config: {0}")]
    Invalid(String),
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text)
    }

    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(text)?;
        config.validate().map_err(ConfigError::Invalid)?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        let budget = self.gpu.vram_budget_mib;
        if budget == 0 {
            return Err("gpu.vram_budget_mib must be greater than 0".into());
        }
        let [lo, hi] = self.server.engine_port_range;
        if lo == 0 || lo > hi {
            return Err(format!(
                "server.engine_port_range [{lo}, {hi}] must be a non-empty inclusive range of non-zero ports"
            ));
        }
        for (name, engine) in &self.engines {
            if engine.command.is_empty() || engine.command[0].is_empty() {
                return Err(format!("engines.{name}.command must not be empty"));
            }
            if !engine.health_path.starts_with('/') {
                return Err(format!(
                    "engines.{name}.health_path {:?} must start with '/'",
                    engine.health_path
                ));
            }
        }
        let mut ids = HashSet::new();
        for model in &self.models {
            if model.id.is_empty() {
                return Err("models: id must not be empty".into());
            }
            if !ids.insert(model.id.as_str()) {
                return Err(format!("models: duplicate id {:?}", model.id));
            }
        }
        for model in &self.models {
            for alias in &model.aliases {
                if alias.is_empty() {
                    return Err(format!("model {:?}: alias must not be empty", model.id));
                }
                if !ids.insert(alias.as_str()) {
                    return Err(format!(
                        "model {:?}: alias {alias:?} is already an id or alias",
                        model.id
                    ));
                }
            }
        }
        for model in &self.models {
            if !self.engines.contains_key(&model.engine) {
                return Err(format!(
                    "model {:?} references unknown engine {:?}",
                    model.id, model.engine
                ));
            }
            if model.vram_mib > budget {
                return Err(format!(
                    "model {:?} needs {} MiB of VRAM, more than gpu.vram_budget_mib ({budget} MiB)",
                    model.id, model.vram_mib
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn idle_limit_secs(&self, model: &ModelConfig) -> u64 {
        model
            .idle_unload_secs
            .unwrap_or(self.server.idle_unload_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_is_valid() {
        let config = Config::from_toml_str(include_str!("../config/example.toml")).unwrap();
        assert_eq!(config.models[0].id, "muse-glimmer-1.5-uncensored");
        assert_eq!(config.models[1].id, "muse-glimmer-1.5-uncensored-tp2");
    }

    const VALID: &str = r#"
[gpu]
vram_budget_mib = 22000

[engines.llama]
command = ["/opt/engines/llama/bin/llama-server"]
env = { LD_LIBRARY_PATH = "/opt/engines/llama/lib" }

[[models]]
id = "a"
engine = "llama"
args = ["--model", "/models/a.gguf"]
vram_mib = 12000

[[models]]
id = "b"
engine = "llama"
vram_mib = 8000
idle_unload_secs = 0
"#;

    fn invalid(text: &str) -> String {
        match Config::from_toml_str(text) {
            Err(ConfigError::Invalid(msg)) => msg,
            other => panic!("expected validation error, got {other:?}"),
        }
    }

    #[test]
    fn valid_config_applies_defaults() {
        let config = Config::from_toml_str(VALID).unwrap();
        assert_eq!(config.server.listen.to_string(), "0.0.0.0:8080");
        assert_eq!(config.server.idle_unload_secs, 1800);
        assert_eq!(config.server.load_timeout_secs, 300);
        assert_eq!(config.server.stop_grace_secs, 10);
        assert_eq!(config.server.engine_port_range, [18100, 18199]);
        let engine = &config.engines["llama"];
        assert_eq!(
            engine.listen_args,
            ["--host", "127.0.0.1", "--port", "{port}"]
        );
        assert_eq!(engine.health_path, "/health");
        let ids: Vec<_> = config.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["a", "b"]);
        assert_eq!(config.idle_limit_secs(&config.models[0]), 1800);
        assert_eq!(config.idle_limit_secs(&config.models[1]), 0);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let text = VALID.replace("[gpu]", "[gpu]\nextra = 1");
        assert!(matches!(
            Config::from_toml_str(&text),
            Err(ConfigError::Parse(_))
        ));
        let text = format!("{VALID}\n[other]\nx = 1\n");
        assert!(matches!(
            Config::from_toml_str(&text),
            Err(ConfigError::Parse(_))
        ));
    }

    #[test]
    fn missing_budget_is_rejected() {
        let text = VALID.replace("vram_budget_mib = 22000", "");
        assert!(matches!(
            Config::from_toml_str(&text),
            Err(ConfigError::Parse(_))
        ));
    }

    #[test]
    fn duplicate_ids_are_rejected() {
        let msg = invalid(&VALID.replace("id = \"b\"", "id = \"a\""));
        assert!(msg.contains("duplicate id \"a\""), "{msg}");
    }

    #[test]
    fn aliases_and_model_env_are_parsed() {
        let text = VALID.replace(
            "idle_unload_secs = 0",
            "aliases = [\"local\", \"local-model\"]\nenv = { PASSES = \"3\" }",
        );
        let config = Config::from_toml_str(&text).unwrap();
        assert!(config.models[0].aliases.is_empty());
        assert!(config.models[0].env.is_empty());
        assert_eq!(config.models[1].aliases, ["local", "local-model"]);
        assert_eq!(config.models[1].env["PASSES"], "3");
    }

    #[test]
    fn clashing_aliases_are_rejected() {
        for aliases in ["[\"a\"]", "[\"b\"]", "[\"x\", \"x\"]", "[\"\"]"] {
            let text = VALID.replace("idle_unload_secs = 0", &format!("aliases = {aliases}"));
            let msg = invalid(&text);
            assert!(msg.contains("alias"), "{aliases}: {msg}");
        }
        let text = VALID.replace(
            "args = [\"--model\", \"/models/a.gguf\"]",
            "aliases = [\"x\"]",
        );
        let text = text.replace("idle_unload_secs = 0", "aliases = [\"x\"]");
        assert!(invalid(&text).contains("alias \"x\""));
    }

    #[test]
    fn unknown_engine_is_rejected() {
        let msg = invalid(&VALID.replace(
            "engine = \"llama\"\nvram_mib = 8000",
            "engine = \"vllm\"\nvram_mib = 8000",
        ));
        assert!(msg.contains("unknown engine \"vllm\""), "{msg}");
    }

    #[test]
    fn vram_over_budget_is_rejected() {
        let msg = invalid(&VALID.replace("vram_mib = 12000", "vram_mib = 22001"));
        assert!(msg.contains("22001 MiB"), "{msg}");
    }

    #[test]
    fn empty_command_is_rejected() {
        let msg = invalid(&VALID.replace(
            "command = [\"/opt/engines/llama/bin/llama-server\"]",
            "command = []",
        ));
        assert!(msg.contains("engines.llama.command"), "{msg}");
    }

    #[test]
    fn bad_port_range_is_rejected() {
        let text = format!("[server]\nengine_port_range = [18200, 18100]\n{VALID}");
        let msg = invalid(&text);
        assert!(msg.contains("engine_port_range"), "{msg}");
        let text = format!("[server]\nengine_port_range = [0, 10]\n{VALID}");
        assert!(invalid(&text).contains("engine_port_range"));
    }

    #[test]
    fn zero_budget_is_rejected() {
        let msg = invalid(&VALID.replace("vram_budget_mib = 22000", "vram_budget_mib = 0"));
        assert!(msg.contains("vram_budget_mib"), "{msg}");
    }
}
