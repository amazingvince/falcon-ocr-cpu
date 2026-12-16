//! The state of each page that the records of a records file name.
use std::collections::{HashMap, HashSet};

/// The state of each page (input path, as given) that records name, after
/// them in order: the last record of a page decides whether it is done. A
/// successful record makes its page done, and a failed one undoes an
/// earlier success, so the page runs again under `--resume`. `T` is what a
/// done page keeps of its record ([`scan_output`](super::scan_output) keeps
/// how it ran); a page keeps nothing else, so the memory follows the number
/// of pages, not the size of their records.
#[derive(Clone, Debug, PartialEq)]
pub struct Pages<T = ()> {
    /// By input path: what its last record keeps when it is a successful
    /// one, `None` when it is a failure.
    last: HashMap<String, Option<T>>,
}

impl<T> Default for Pages<T> {
    fn default() -> Self {
        Self { last: HashMap::new() }
    }
}

impl<T> Pages<T> {
    /// Count the record of `path` that follows those counted so far: `done`
    /// is what a successful record keeps, `None` stands for a failed one.
    /// It replaces whatever an earlier record of the page said.
    pub fn settle(&mut self, path: &str, done: Option<T>) {
        match self.last.get_mut(path) {
            Some(last) => *last = done,
            None => {
                self.last.insert(path.to_owned(), done);
            }
        }
    }

    /// Whether the last record of `path` is a successful one.
    pub fn is_done(&self, path: &str) -> bool {
        matches!(self.last.get(path), Some(Some(_)))
    }

    /// The pages whose last record is a successful one, each with what it
    /// keeps of that record.
    pub fn into_done(self) -> impl Iterator<Item = (String, T)> {
        self.last.into_iter().filter_map(|(path, done)| Some((path, done?)))
    }
}

impl Pages {
    /// The pages `done` holds, each done: the state of a records file whose
    /// done pages are known, before more records follow.
    pub fn of_done(done: &HashSet<String>) -> Self {
        Self {
            last: done.iter().map(|path| (path.clone(), Some(()))).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_record_of_a_page_decides_whether_it_is_done() {
        let mut pages = Pages::of_done(&HashSet::from(["a.png".to_owned(), "b.png".to_owned()]));
        pages.settle("a.png", None);
        pages.settle("c.png", Some(()));
        pages.settle("d.png", Some(()));
        pages.settle("d.png", None);
        pages.settle("e.png", None);
        pages.settle("e.png", Some(()));
        let done = |pages: &Pages| ["a.png", "b.png", "c.png", "d.png", "e.png", "f.png"].map(|p| pages.is_done(p));
        assert_eq!(done(&pages), [false, true, true, false, true, false]);
        let mut paths: Vec<String> = pages.into_done().map(|(path, ())| path).collect();
        paths.sort();
        assert_eq!(paths, ["b.png", "c.png", "e.png"]);
    }
}
