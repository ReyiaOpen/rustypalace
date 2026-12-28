//! Asks a language model for structured answers. Everything here is optional: nothing in the
//! palace needs a model, and no text goes to another network unless the user agreed to that.

use std::net::{IpAddr, Ipv4Addr};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use regex::Regex;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Provider {
    /// Models on this computer, through Ollama.
    Ollama,
    /// Any server with the OpenAI chat API, such as vLLM, LM Studio, llama.cpp or OpenRouter.
    OpenaiCompat,
    /// The Anthropic Messages API.
    Anthropic,
}

/// How to reach a language model. Shared by the commands that can use one.
#[derive(Args, Clone, Debug, Default)]
pub struct Options {
    #[arg(long, value_enum, env = "MEMPALACE_LLM_PROVIDER")]
    pub llm_provider: Option<Provider>,
    /// Model name. `auto` takes the one an OpenAI-compatible server offers.
    #[arg(long, env = "MEMPALACE_LLM_MODEL")]
    pub llm_model: Option<String>,
    /// Address of the server.
    #[arg(long, env = "MEMPALACE_LLM_ENDPOINT")]
    pub llm_endpoint: Option<String>,
    #[arg(long, env = "MEMPALACE_LLM_KEY", hide_env_values = true)]
    pub llm_api_key: Option<String>,
    /// Agree to send excerpts of your files to a server outside your network.
    #[arg(long, env = "MEMPALACE_ACCEPT_EXTERNAL_LLM")]
    pub accept_external_llm: bool,
}

pub struct Llm {
    client: reqwest::Client,
    provider: Provider,
    endpoint: String,
    model: String,
    key: Option<String>,
    /// Fields a server refused are left out from then on.
    temperature: AtomicBool,
    json_mode: AtomicBool,
}

#[derive(Debug)]
struct Refused {
    status: u16,
    detail: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the model server answered {}: {}", self.status, self.detail)
    }
}

impl std::error::Error for Refused {}

fn is_private(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(a) => {
            let shared = u32::from(a) >> 22 == u32::from(Ipv4Addr::new(100, 64, 0, 0)) >> 22;
            a.is_loopback() || a.is_private() || a.is_link_local() || shared
        }
        IpAddr::V6(a) => match a.to_ipv4_mapped() {
            Some(a) => is_private(IpAddr::V4(a)),
            None => a.is_loopback() || a.is_unique_local() || a.is_unicast_link_local(),
        },
    }
}

/// Whether an address stays on this computer or its own network. Names count when all they
/// resolve to does, and only names that cannot be public ones are looked up.
pub async fn is_local(url: &reqwest::Url) -> bool {
    let Some(host) = url.host_str() else { return false };
    let host = host.trim_matches(['[', ']']);
    if let Ok(address) = host.parse::<IpAddr>() {
        return is_private(address);
    }
    let name = host.trim_end_matches('.').to_lowercase();
    if name == "localhost" {
        return true;
    }
    if name.contains('.') && !name.ends_with(".local") && name != "host.docker.internal" {
        return false;
    }
    let Ok(found) = tokio::net::lookup_host((host, 80)).await else { return false };
    let found: Vec<_> = found.collect();
    !found.is_empty() && found.iter().all(|a| is_private(a.ip()))
}

/// Hides keys that a server's message or an address may repeat.
fn redact(text: &str) -> String {
    static SECRETS: LazyLock<[(Regex, &str); 4]> = LazyLock::new(|| {
        [
            (r"\bsk-[A-Za-z0-9_\-]{6,}", "sk-***"),
            (r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]+", "Bearer ***"),
            (r"(//)[^/@\s]*@", "$1***@"),
            (
                r#"(?i)((?:api[_-]?key|token|secret|password)["'\s]*[:=]\s*["']?)[A-Za-z0-9._\-]{8,}"#,
                "$1***",
            ),
        ]
        .map(|(p, to)| (Regex::new(p).unwrap(), to))
    });
    let hide = |text: String, (p, to): &(Regex, &str)| p.replace_all(&text, *to).into_owned();
    SECRETS.iter().fold(text.to_owned(), hide)
}

impl Llm {
    /// Connects to the configured model, or returns None when none is configured.
    pub async fn connect(o: &Options) -> Result<Option<Self>> {
        if o.llm_model.is_none() && o.llm_endpoint.is_none() && o.llm_provider.is_none() {
            return Ok(None);
        }
        let guess =
            if o.llm_endpoint.is_some() { Provider::OpenaiCompat } else { Provider::Ollama };
        let provider = o.llm_provider.unwrap_or(guess);
        let endpoint = o.llm_endpoint.clone().or_else(|| match provider {
            Provider::Ollama => Some("http://localhost:11434".into()),
            Provider::Anthropic => Some("https://api.anthropic.com".into()),
            Provider::OpenaiCompat => None,
        });
        let endpoint = endpoint.context("this model provider needs --llm-endpoint")?;
        let url = reqwest::Url::parse(&endpoint).context("--llm-endpoint is not an address")?;
        ensure!(matches!(url.scheme(), "http" | "https"), "--llm-endpoint must be http or https");
        // Checked before anything is sent, the key included.
        if !o.accept_external_llm && !is_local(&url).await {
            bail!(
                "{} is outside your network, and excerpts of your files would be sent to it. \
                 Add --accept-external-llm to agree",
                redact(&endpoint)
            );
        }
        let common = match provider {
            Provider::Anthropic => std::env::var("ANTHROPIC_API_KEY").ok(),
            Provider::OpenaiCompat => std::env::var("OPENAI_API_KEY").ok(),
            Provider::Ollama => None,
        };
        let key = o.llm_api_key.clone().or(common).filter(|k| !k.is_empty());
        ensure!(provider != Provider::Anthropic || key.is_some(), "Anthropic needs --llm-api-key");
        let mut llm = Self {
            // A redirect could lead text out of the network that was just checked.
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(180))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            provider,
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            model: o.llm_model.clone().context("name a model with --llm-model")?,
            key,
            temperature: AtomicBool::new(true),
            json_mode: AtomicBool::new(true),
        };
        llm.check().await?;
        Ok(Some(llm))
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    fn openai_url(&self, leaf: &str) -> String {
        let base = self.endpoint.trim_end_matches("/chat/completions");
        let base = if base.ends_with("/v1") { base.to_owned() } else { format!("{base}/v1") };
        format!("{base}/{leaf}")
    }

    async fn read(request: reqwest::RequestBuilder) -> Result<Value> {
        let response = request.send().await;
        // The address can hold a key, so it stays out of the message.
        let response = response.map_err(|e| e.without_url()).context("the model server is down")?;
        let status = response.status().as_u16();
        let body = response.text().await.unwrap_or_default();
        if !(200..300).contains(&status) {
            let detail = if matches!(status, 401 | 403) { "check the key" } else { body.as_str() };
            let detail = redact(&detail.chars().take(500).collect::<String>());
            return Err(Refused { status, detail }.into());
        }
        serde_json::from_str(&body).context("the model server did not answer with JSON")
    }

    async fn check(&mut self) -> Result<()> {
        let quick = Duration::from_secs(10);
        match self.provider {
            Provider::Anthropic => {}
            Provider::Ollama => {
                let url = format!("{}/api/tags", self.endpoint);
                let list = Self::read(self.client.get(url).timeout(quick)).await?;
                let models = list["models"].as_array().cloned().unwrap_or_default();
                let wanted = [self.model.clone(), format!("{}:latest", self.model)];
                let found = models.iter().filter_map(|m| m["name"].as_str());
                if !found.into_iter().any(|n| wanted.iter().any(|w| w == n)) {
                    bail!("Ollama does not have {0}; run `ollama pull {0}`", self.model);
                }
            }
            Provider::OpenaiCompat if self.model == "auto" => {
                let mut request = self.client.get(self.openai_url("models")).timeout(quick);
                if let Some(key) = &self.key {
                    request = request.bearer_auth(key);
                }
                let list = Self::read(request).await?;
                let first = list["data"][0]["id"].as_str().context("the server offers no model")?;
                self.model = first.to_owned();
            }
            Provider::OpenaiCompat => {}
        }
        Ok(())
    }

    /// Asks for a JSON object. `most` limits the length of the answer.
    pub async fn ask(&self, system: &str, user: &str, most: u32) -> Result<Value> {
        let mut last = None;
        for wait in [0, 1, 2] {
            tokio::time::sleep(Duration::from_secs(wait)).await;
            let error = match self.answer(system, user, most).await {
                Ok(text) => match parse_reply(&text) {
                    Some(value) => return Ok(value),
                    None => anyhow::anyhow!("the model did not answer with JSON"),
                },
                Err(e) => match e.downcast_ref::<Refused>() {
                    Some(r) if !matches!(r.status, 429 | 500..=599) => return Err(e),
                    Some(_) => e,
                    None => return Err(e),
                },
            };
            last = Some(error);
        }
        Err(last.expect("there was at least one attempt"))
    }

    async fn answer(&self, system: &str, user: &str, most: u32) -> Result<String> {
        let messages = json!([
            {"role": "system", "content": system}, {"role": "user", "content": user}]);
        let (text, cut) = match self.provider {
            Provider::Ollama => {
                let body = json!({
                    "model": self.model, "messages": messages, "stream": false, "format": "json",
                    "options": {"temperature": 0.1, "num_predict": most},
                });
                let url = format!("{}/api/chat", self.endpoint);
                let reply = Self::read(self.client.post(url).json(&body)).await?;
                (reply["message"]["content"].clone(), reply["done_reason"] == "length")
            }
            Provider::Anthropic => {
                let body = json!({
                    "model": self.model, "max_tokens": most,
                    "system": format!("{system}\n\nRespond with valid JSON only, no prose."),
                    "messages": [{"role": "user", "content": user}],
                });
                let request = self
                    .client
                    .post(format!("{}/v1/messages", self.endpoint))
                    .header("x-api-key", self.key.as_deref().unwrap_or(""))
                    .header("anthropic-version", "2023-06-01")
                    .json(&body);
                let reply = Self::read(request).await?;
                let blocks = reply["content"].as_array().cloned().unwrap_or_default();
                let text: String = blocks.iter().filter_map(|b| b["text"].as_str()).collect();
                (text.into(), reply["stop_reason"] == "max_tokens")
            }
            Provider::OpenaiCompat => {
                let reply = self.openai(messages, most).await?;
                let choice = &reply["choices"][0];
                (choice["message"]["content"].clone(), choice["finish_reason"] == "length")
            }
        };
        ensure!(!cut, "the model's answer was cut off");
        let text = text.as_str().filter(|t| !t.trim().is_empty());
        Ok(text.context("the model answered with nothing")?.to_owned())
    }

    /// Servers differ in which fields they take, so one that is refused is left out.
    async fn openai(&self, messages: Value, most: u32) -> Result<Value> {
        let mut body = json!({
            "model": self.model, "messages": messages, "max_tokens": most,
            // Models that reason could spend the whole answer on it.
            "reasoning_effort": "none",
        });
        if self.temperature.load(Ordering::Relaxed) {
            body["temperature"] = json!(0.1);
        }
        if self.json_mode.load(Ordering::Relaxed) {
            body["response_format"] = json!({"type": "json_object"});
        }
        loop {
            let mut request = self.client.post(self.openai_url("chat/completions")).json(&body);
            if let Some(key) = &self.key {
                request = request.bearer_auth(key);
            }
            let error = match Self::read(request).await {
                Ok(reply) => return Ok(reply),
                Err(e) => e,
            };
            let fields = body.as_object_mut().expect("the body is an object");
            let detail = match error.downcast_ref::<Refused>() {
                Some(r) if r.status == 400 => r.detail.as_str(),
                _ => return Err(error),
            };
            if detail.contains("max_completion_tokens") && fields.contains_key("max_tokens") {
                fields.remove("max_tokens");
                // This limit also counts reasoning.
                fields.insert("max_completion_tokens".into(), (most * 4).into());
            } else if detail.contains("temperature") && fields.contains_key("temperature") {
                fields.remove("temperature");
                self.temperature.store(false, Ordering::Relaxed);
            } else if detail.contains("response_format") && fields.contains_key("response_format") {
                fields.remove("response_format");
                self.json_mode.store(false, Ordering::Relaxed);
            } else if fields.remove("reasoning_effort").is_none() {
                return Err(error);
            }
        }
    }
}

/// Finds the JSON in an answer that may wrap it in a code block or in prose.
fn parse_reply(text: &str) -> Option<Value> {
    static FENCED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"```[a-zA-Z]*\s*([\s\S]*?)\s*```").unwrap());
    let good = |v: &Value| v.is_object() || v.is_array();
    let text = text.trim();
    let mut found: Vec<Value> = serde_json::from_str(text).ok().into_iter().filter(good).collect();
    let fenced = FENCED.captures_iter(text).filter_map(|c| serde_json::from_str(&c[1]).ok());
    found.extend(fenced.filter(good));
    let mut from = 0;
    while let Some(start) = text[from..].find(['{', '[']).map(|i| i + from) {
        let mut stream = serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
        match stream.next() {
            Some(Ok(value)) => {
                from = start + stream.byte_offset();
                found.push(value);
            }
            // An object inside a broken one must not stand in for it.
            Some(Err(e)) if e.is_eof() => break,
            _ => from = start + 1,
        }
    }
    let object = found.iter().position(Value::is_object).unwrap_or(0);
    (!found.is_empty()).then(|| found.swap_remove(object))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_is_found_in_prose() {
        let want = json!({"a": [1]});
        for text in
            ["{\"a\": [1]}", "Sure [1]:\n```json\n{\"a\": [1]}\n```", "It is {\"a\": [1]} I think"]
        {
            assert_eq!(parse_reply(text).unwrap(), want, "{text}");
        }
        assert!(parse_reply("{\"a\": {\"b\": 1}, ").is_none());
        assert!(parse_reply("no").is_none());
    }

    #[tokio::test]
    async fn only_private_addresses_are_local() {
        for (url, local) in [
            ("http://localhost:1", true),
            ("http://127.0.0.1", true),
            ("http://[::1]:8", true),
            ("http://192.168.1.4", true),
            ("http://100.100.1.1", true),
            ("http://100.128.0.1", false),
            ("https://api.example.com", false),
            ("http://localhost.example.com", false),
            ("http://8.8.8.8", false),
        ] {
            assert_eq!(is_local(&url.parse().unwrap()).await, local, "{url}");
        }
    }

    #[test]
    fn keys_are_hidden() {
        let text = redact("sk-abcdefgh at https://me:pw@host/?api_key=12345678901 Bearer xyz");
        assert_eq!(text, "sk-*** at https://***@host/?api_key=*** Bearer ***");
    }
}
