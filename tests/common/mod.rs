//! Where the tests keep their palaces: in PostgreSQL if RUSTYPALACE_TEST_DSN names a server, or
//! in Chroma's files if RUSTYPALACE_TEST_STORAGE is `chroma`.

pub fn on_chroma() -> bool {
    std::env::var("RUSTYPALACE_TEST_STORAGE").is_ok_and(|s| s == "chroma")
}

/// Arguments that name a palace of its own, or `None` if the tests have nowhere to keep one.
pub fn palace(name: &str) -> Option<Vec<String>> {
    let id = hex::encode(rand::random::<[u8; 6]>());
    let args = if on_chroma() {
        let folder = std::env::temp_dir().join(format!("rustypalace-test/{name}-{id}/palace"));
        ["--storage".into(), "chroma".into(), "--palace".into(), folder.display().to_string()]
    } else if let Ok(dsn) = std::env::var("RUSTYPALACE_TEST_DSN") {
        ["--dsn".into(), dsn, "--palace".into(), format!("/test/{name}/{id}")]
    } else {
        eprintln!("skipped: neither RUSTYPALACE_TEST_DSN nor RUSTYPALACE_TEST_STORAGE is set");
        return None;
    };
    Some(args.into())
}
