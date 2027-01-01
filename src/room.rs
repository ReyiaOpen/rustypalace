//! How much memory the machine has to spare.

use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    /// What programs can still take without others having to give something up.
    pub free: u64,
    pub total: u64,
}

impl Room {
    /// `None` on systems that do not say.
    pub fn now() -> Option<Self> {
        let machine = of_machine(&std::fs::read_to_string("/proc/meminfo").ok()?)?;
        // A container or a service can have a limit of its own, and so can all that it is part of.
        let groups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let limits = groups.lines().flat_map(|line| {
            let mut parts = line.splitn(3, ':').skip(1);
            let (base, files) = match parts.next() {
                Some("") => ("/sys/fs/cgroup", &NEW),
                Some("memory") => ("/sys/fs/cgroup/memory", &OLD),
                _ => return vec![],
            };
            let path = parts.next().unwrap_or_default().trim_start_matches('/');
            let folders = Path::new(path).ancestors();
            folders.filter_map(|folder| of_group(&Path::new(base).join(folder), files)).collect()
        });
        limits.chain([machine]).min_by_key(|room| room.free)
    }
}

/// The files with the limit of a group, with what it uses, and the start of the names in
/// `memory.stat`, in the two versions of Linux's control groups.
type Files = [&'static str; 3];
const NEW: Files = ["memory.max", "memory.current", ""];
const OLD: Files = ["memory.limit_in_bytes", "memory.usage_in_bytes", "total_"];

fn number(text: &str, name: &str) -> Option<u64> {
    let line = text.lines().find_map(|line| line.strip_prefix(name))?;
    line.trim_start_matches(':').split_whitespace().next()?.parse().ok()
}

fn of_machine(about: &str) -> Option<Room> {
    let bytes = |name| Some(number(about, name)? * 1024);
    Some(Room { free: bytes("MemAvailable")?, total: bytes("MemTotal")? })
}

/// `None` for a group without a limit.
fn of_group(folder: &Path, [most, used, start]: &Files) -> Option<Room> {
    let read = |name: &str| std::fs::read_to_string(folder.join(name)).ok();
    let total: u64 = read(most)?.trim().parse().ok().filter(|most| *most < 1 << 60)?;
    let used: u64 = read(used)?.trim().parse().ok()?;
    let about = read("memory.stat")?;
    // What the system keeps of files goes when programs need the memory.
    let files = |kind| number(&about, &format!("{start}{kind}_file "));
    let used = used.saturating_sub(files("active")? + files("inactive")?);
    Some(Room { free: total.saturating_sub(used), total })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_reads_what_linux_says() {
        let about = "MemTotal:       1000 kB\nMemFree:  10 kB\nMemAvailable:    400 kB\n";
        assert_eq!(of_machine(about), Some(Room { free: 400 << 10, total: 1000 << 10 }));
        let folder = std::env::temp_dir().join(format!("room-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let about = "anon 500\ninactive_file 100\nactive_file 50\ntotal_active_file 9\n\
                     total_inactive_file 1\n";
        let write = |name: &str, text: &str| std::fs::write(folder.join(name), text).unwrap();
        write("memory.stat", about);
        write("memory.max", "1000\n");
        write("memory.current", "700\n");
        assert_eq!(of_group(&folder, &NEW), Some(Room { free: 450, total: 1000 }));
        assert_eq!(of_group(&folder, &OLD), None);
        write("memory.limit_in_bytes", "1000\n");
        write("memory.usage_in_bytes", "700\n");
        assert_eq!(of_group(&folder, &OLD), Some(Room { free: 310, total: 1000 }));
        write("memory.max", "max\n");
        assert_eq!(of_group(&folder, &NEW), None);
        std::fs::remove_dir_all(&folder).unwrap();
        #[cfg(target_os = "linux")]
        assert!(Room::now().is_some_and(|room| room.free > 0 && room.free <= room.total));
    }
}
