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


impl<T> Counter<T>
where
    T: Ord,
{
    pub fn most_common(&self, k: usize) -> Vec<(usize, &T)> {
        let mut heap = BinaryHeap::with_capacity(k + 1);
        for (x, &count) in self.0.iter() {
            heap.push(Reverse((count, x)));
            if heap.len() > k {
                heap.pop();
            }
        }
        heap.into_sorted_vec().into_iter().map(|r| r.0).collect()
    }
    pub fn least_common(&self, k: usize) -> Vec<(usize, &T)> {
        let mut heap = BinaryHeap::with_capacity(k + 1);
        for (x, &count) in self.0.iter() {
            heap.push((count, x));
            if heap.len() > k {
                heap.pop();
            }
        }
        heap.into_sorted_vec()
    }
}

