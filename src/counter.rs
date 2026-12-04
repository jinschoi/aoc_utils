use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;

#[derive(Debug)]
pub struct Counter<T>(pub HashMap<T, usize>);

impl<T> FromIterator<T> for Counter<T>
where
    T: PartialEq + Eq + Hash,
{
    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut counter = HashMap::new();
        for k in iter {
            *counter.entry(k).or_default() += 1;
        }
        Self(counter)
    }
}

impl<T> From<&[T]> for Counter<T>
where
    T: PartialEq + Eq + Hash + Clone,
{
    fn from(slice: &[T]) -> Self {
        slice.iter().cloned().collect::<Self>()
    }
}
