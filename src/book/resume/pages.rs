//! The state of each page that the records of a records file name.
use std::collections::{HashMap, HashSet};

/// The state of each page (input path, as given) that records name, after
/// them in order: the last record of a page decides whether it is done. A
/// successful record makes its page done, and a failed one undoes an
/// earlier success, so the page runs again under `--resume`. `T` is what a
/// done page keeps of its record ([`scan_output`](super::scan_output) keeps
/// the number of how it ran); a page keeps nothing else, so the memory
/// follows the number of pages, not the size of their records.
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
    pub fn contains(&self, path: &str) -> bool {
        self.get(path).is_some()
    }

    /// What the last record of `path` keeps, when it is a successful one.
    pub fn get(&self, path: &str) -> Option<&T> {
        self.last.get(path)?.as_ref()
    }

    /// The pages whose last record is a successful one, each with what it
    /// keeps of that record.
    pub fn done(&self) -> impl Iterator<Item = (&String, &T)> {
        self.last.iter().filter_map(|(path, done)| Some((path, done.as_ref()?)))
    }

    /// The paths of the pages whose last record is a successful one.
    pub fn iter(&self) -> impl Iterator<Item = &String> {
        self.done().map(|(path, _)| path)
    }

    /// The number of pages whose last record is a successful one.
    pub fn len(&self) -> usize {
        self.done().count()
    }

    /// Whether no page's last record is a successful one.
    pub fn is_empty(&self) -> bool {
        self.done().next().is_none()
    }

    /// The same pages done, keeping nothing of their records: the state
    /// that more records, which keep nothing, then follow.
    pub fn done_only(&self) -> Pages {
        Pages {
            last: self.iter().map(|path| (path.clone(), Some(()))).collect(),
        }
    }
}

impl<'a, T> IntoIterator for &'a Pages<T> {
    type Item = &'a String;
    type IntoIter = Box<dyn Iterator<Item = &'a String> + 'a>;

    /// The paths of the done pages ([`Pages::iter`]).
    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

impl FromIterator<String> for Pages {
    /// Every page of `paths` done.
    fn from_iter<I: IntoIterator<Item = String>>(paths: I) -> Self {
        Self {
            last: paths.into_iter().map(|path| (path, Some(()))).collect(),
        }
    }
}

impl<T> PartialEq<HashSet<String>> for Pages<T> {
    /// Whether the done pages are exactly `paths`.
    fn eq(&self, paths: &HashSet<String>) -> bool {
        self.len() == paths.len() && paths.iter().all(|path| self.contains(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_record_of_a_page_decides_whether_it_is_done() {
        let mut pages: Pages = ["a.png", "b.png"].map(String::from).into_iter().collect();
        pages.settle("a.png", None);
        pages.settle("c.png", Some(()));
        pages.settle("d.png", Some(()));
        pages.settle("d.png", None);
        pages.settle("e.png", None);
        pages.settle("e.png", Some(()));
        let done = |pages: &Pages| ["a.png", "b.png", "c.png", "d.png", "e.png", "f.png"].map(|p| pages.contains(p));
        assert_eq!(done(&pages), [false, true, true, false, true, false]);
        assert_eq!(pages, HashSet::from(["b.png", "c.png", "e.png"].map(String::from)));
        assert_eq!((pages.len(), pages.is_empty()), (3, false));
        assert!(Pages::<u32>::default().is_empty());
    }
}
