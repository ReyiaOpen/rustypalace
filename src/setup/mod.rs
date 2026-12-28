//! Prepares a project for mining: who and what it is about, and which rooms it has.

pub mod names;
pub mod origin;
pub mod rooms;
pub mod scan;

use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::config::Settings;
use crate::llm::Llm;
use crate::mine::registry::{Registry, write_json};
use crate::mine::{self, project};
use crate::text::wing_slug;

/// A name, with the reasons for thinking that it is one.
#[derive(Clone, Debug, Default)]
pub struct Found {
    pub name: String,
    pub confidence: f64,
    pub frequency: usize,
    pub signs: Vec<String>,
    /// A manifest or commits vouch for it, so no model is asked.
    pub certain: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Detected {
    pub people: Vec<Found>,
    pub projects: Vec<Found>,
    pub topics: Vec<Found>,
    pub uncertain: Vec<Found>,
    /// Names the user gave to AI agents.
    pub personas: Vec<Found>,
}

impl Detected {
    fn all(&self) -> impl Iterator<Item = &Found> {
        let lists = [&self.people, &self.projects, &self.topics, &self.uncertain, &self.personas];
        lists.into_iter().flatten()
    }

    /// Adds names that are not here yet.
    fn add(&mut self, other: Self) {
        let known: Vec<String> = self.all().map(|f| f.name.to_lowercase()).collect();
        let new = |f: &Found| !known.contains(&f.name.to_lowercase());
        self.people.extend(other.people.into_iter().filter(new));
        self.projects.extend(other.projects.into_iter().filter(new));
        self.topics.extend(other.topics.into_iter().filter(new));
        self.uncertain.extend(other.uncertain.into_iter().filter(new));
    }

    /// Takes the names of AI agents out of the people.
    fn part_personas(&mut self, origin: &Value) {
        let names = origin["result"]["agent_persona_names"].as_array().into_iter().flatten();
        let names: Vec<String> = names.filter_map(Value::as_str).map(str::to_lowercase).collect();
        let agent = |f: &mut Found| names.contains(&f.name.to_lowercase());
        self.personas.extend(self.people.extract_if(.., agent));
        self.personas.extend(self.uncertain.extract_if(.., agent));
    }
}

/// Everything that can be told about a project's names without asking the user.
pub async fn detect(
    settings: &Settings,
    root: &Path,
    llm: Option<&Llm>,
    origin: &Value,
) -> Detected {
    let mut found = scan::detect(root).await;
    let real = found.all().next().is_some();
    let mut prose = names::detect(root, &mine::names(settings).lexicon);
    if real && llm.is_none() {
        // With real projects at hand, guesses are noise.
        prose.uncertain.clear();
    }
    found.add(prose);
    if let Some(llm) = llm {
        found = names::refine(found, root, llm, origin, real).await;
    }
    found.part_personas(origin);
    found
}

fn ask(question: &str) -> Result<String> {
    print!("{question}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    let read = std::io::stdin().lock().read_line(&mut line)?;
    ensure!(read > 0, "there is nobody to answer; use --yes to accept what was found");
    Ok(line.trim().to_owned())
}

fn remove<T>(from: &mut Vec<T>, numbers: &str) {
    let numbers: Vec<usize> = numbers.split(',').filter_map(|n| n.trim().parse().ok()).collect();
    let mut at = 0;
    from.retain(|_| {
        at += 1;
        !numbers.contains(&at)
    });
}

fn numbered<'a>(names: impl Iterator<Item = &'a String>) -> String {
    let names: Vec<_> = names.enumerate().map(|(i, n)| format!("{}. {n}", i + 1)).collect();
    if names.is_empty() { "none".into() } else { names.join("  ") }
}

struct Names {
    people: Vec<String>,
    projects: Vec<String>,
    topics: Vec<String>,
}

fn confirm_names(found: &Detected, yes: bool) -> Result<Names> {
    for (title, list) in [
        ("People", &found.people),
        ("Projects", &found.projects),
        ("Topics", &found.topics),
        ("AI agents", &found.personas),
        ("Not sure", &found.uncertain),
    ] {
        if !list.is_empty() {
            println!("\n{title}");
        }
        for f in list {
            let signs = f.signs.iter().take(2).cloned().collect::<Vec<_>>().join(", ");
            println!("  {:<24} {:>3.0}%  {signs}", f.name, f.confidence * 100.0);
        }
    }
    let list = |f: &[Found]| f.iter().map(|f| f.name.clone()).collect::<Vec<_>>();
    let mut names = Names {
        people: list(&found.people),
        projects: list(&found.projects),
        topics: list(&found.topics),
    };
    if yes {
        return Ok(names);
    }
    let choice = ask("\nKeep these names? [Enter: yes, e: edit, a: add] ")?.to_lowercase();
    if choice.starts_with('e') {
        for f in &found.uncertain {
            match ask(&format!("  {}: p for person, r for project, Enter to skip: ", f.name))?
                .as_str()
            {
                "p" => names.people.push(f.name.clone()),
                "r" => names.projects.push(f.name.clone()),
                _ => {}
            }
        }
        for (kind, list) in [("people", &mut names.people), ("projects", &mut names.projects)] {
            println!("  {kind}: {}", numbered(list.iter()));
            remove(list, &ask("  Numbers to remove, with commas between them: ")?);
        }
    }
    if choice.starts_with(['e', 'a']) {
        loop {
            let name = ask("  A name to add (Enter to stop): ")?;
            if name.is_empty() {
                break;
            }
            match ask(&format!("  {name}: p for person, r for project: "))?.as_str() {
                "p" => names.people.push(name),
                "r" => names.projects.push(name),
                _ => {}
            }
        }
    }
    Ok(names)
}

fn confirm_rooms(mut rooms: Vec<rooms::Room>, yes: bool) -> Result<Vec<rooms::Room>> {
    println!("\nRooms");
    for room in &rooms {
        println!("  {:<24} {}", room.name, room.description);
    }
    if yes {
        return Ok(rooms);
    }
    let choice = ask("\nKeep these rooms? [Enter: yes, e: edit, a: add] ")?.to_lowercase();
    if choice.starts_with('e') {
        println!("  {}", numbered(rooms.iter().map(|r| &r.name)));
        remove(&mut rooms, &ask("  Numbers to remove, with commas between them: ")?);
    }
    if choice.starts_with(['e', 'a']) {
        loop {
            let name = ask("  A room to add (Enter to stop): ")?.to_lowercase().replace(' ', "_");
            if name.is_empty() {
                break;
            }
            let description = ask("  What belongs in it: ")?;
            rooms.push(rooms::Room { keywords: vec![name.clone()], name, description });
        }
    }
    Ok(rooms)
}

/// Writes `entities.json`, unless the file is a link or belongs to something else.
fn save_names(root: &Path, names: &Names) -> Result<()> {
    let path = root.join("entities.json");
    ensure!(
        rooms::is_plain(&path),
        "{} is not a regular file, so it was left alone",
        path.display()
    );
    let old: Option<Value> =
        std::fs::read(&path).ok().and_then(|r| serde_json::from_slice(&r).ok());
    let codes = old.is_some_and(|o| o.get("entities").is_some() && o.get("people").is_none());
    ensure!(!codes, "{} holds the codes of `mempalace compress`, so it was kept", path.display());
    let data = json!({
        "people": names.people, "projects": names.projects, "topics": names.topics,
    });
    write_json(&path, &data)
}

pub struct Options {
    /// Accept what is found without asking.
    pub yes: bool,
    /// Mine without asking.
    pub mine: bool,
}

/// Sets a project up, and returns whether to mine it now.
pub async fn run(settings: &Settings, folder: &str, llm: Option<&Llm>, o: Options) -> Result<bool> {
    let root = project::resolve(folder)?;
    ensure!(root.is_dir(), "{} is not a folder", root.display());
    let origin = origin::detect(settings, &root, llm).await?;
    let told = &origin["result"];
    if told["likely_ai_dialogue"] == true && told["confidence"].as_f64() >= Some(0.5) {
        let platform = told["primary_platform"].as_str().unwrap_or("an AI");
        println!("These look like conversations with {platform}.");
    }
    let found = detect(settings, &root, llm, &origin).await;
    let wing = project::Config::load(&root).map(|c| c.wing);
    let slug = || wing_slug(&root.file_name().unwrap_or_default().to_string_lossy());
    let wing = wing.unwrap_or_else(|_| slug());
    if found.all().next().is_some() {
        let names = confirm_names(&found, o.yes)?;
        if let Err(e) = save_names(&root, &names) {
            eprintln!("{e:#}");
        }
        let mut registry = Registry::load(&settings.state_dir());
        let lists =
            [("people", names.people), ("projects", names.projects), ("topics", names.topics)];
        registry.merge(&lists, &wing);
        if let Err(e) = registry.save() {
            eprintln!("{e:#}");
        }
    } else {
        println!("No names found.");
    }
    let rooms = confirm_rooms(rooms::propose(&root), o.yes)?;
    let config = rooms::save(&root, &wing, &rooms).context("the rooms were not saved")?;
    println!("\nSaved wing {wing} with {} rooms to {}", rooms.len(), config.display());
    if rooms::ignore(&root).unwrap_or(false) {
        println!("Added MemPalace's files to .gitignore");
    }
    let files = project::scan(&root, &project::Scan::default(), &mut Vec::new());
    let size: u64 = files.iter().filter_map(|f| f.metadata().ok()).map(|m| m.len()).sum();
    println!("{} files ({:.1} MB) can be mined.", files.len(), size as f64 / 1e6);
    if o.mine {
        return Ok(true);
    }
    let answer = ask("Mine them now? [Y/n] ").unwrap_or_else(|_| "n".into()).to_lowercase();
    Ok(matches!(answer.as_str(), "" | "y" | "yes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_names_win_and_agents_are_set_apart() {
        let f = |name: &str| Found { name: name.into(), ..Found::default() };
        let mut found = Detected { projects: vec![f("Shop")], ..Detected::default() };
        let people = vec![f("shop"), f("Echo"), f("Ada")];
        found.add(Detected { people, ..Detected::default() });
        found.part_personas(&json!({"result": {"agent_persona_names": ["echo"]}}));
        let names = |f: &[Found]| f.iter().map(|f| f.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&found.people), ["Ada"]);
        assert_eq!(names(&found.personas), ["Echo"]);
    }

    #[test]
    fn numbers_remove_entries() {
        let mut list = vec!["a", "b", "c"];
        remove(&mut list, "1, 3,x");
        assert_eq!(list, ["b"]);
    }
}
