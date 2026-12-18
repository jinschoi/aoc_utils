use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::ops::Neg;

use num::Integer;
use num::rational::Ratio;
use num::Zero;

/// Operations on the right-hand side of a row during elimination.
pub trait EliminationRhs<Q> {
    fn scale(&mut self, factor: &Q);
    fn sub_scaled(&mut self, other: &Self, factor: &Q);
    fn is_zero(&self) -> bool;
}

impl<I> EliminationRhs<Ratio<I>> for Ratio<I>
where
    I: Integer + Clone,
{
    fn scale(&mut self, factor: &Self) {
        *self = &*self * factor;
    }

    fn sub_scaled(&mut self, other: &Self, factor: &Self) {
        *self = &*self - other * factor;
    }

    fn is_zero(&self) -> bool {
        Zero::is_zero(self)
    }
}

struct Row<I, R> {
    coefficients: BTreeMap<usize, Ratio<I>>,
    rhs: R,
}

/// A sparse system with rational coefficients backed by integers of type `I`.
pub struct GaussianSolver<I, R> {
    rows: Vec<Row<I, R>>,
}

/// A consistent system in reduced row-echelon form.
pub struct ReducedSystem<I, R> {
    pivot_rows: BTreeMap<usize, Row<I, R>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InconsistentSystem;

impl fmt::Display for InconsistentSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the system of equations is inconsistent")
    }
}

impl Error for InconsistentSystem {}

impl<I, R> Default for GaussianSolver<I, R> {
    fn default() -> Self {
        Self { rows: Vec::new() }
    }
}

impl<I, R> GaussianSolver<I, R>
where
    I: Integer + Clone + Neg<Output = I>,
    R: EliminationRhs<Ratio<I>>,
{
    /// Adds an equation. Repeated entries for a column are summed.
    pub fn add_equation<C>(&mut self, coefficients: C, rhs: R)
    where
        C: IntoIterator<Item = (usize, Ratio<I>)>,
    {
        let mut row = BTreeMap::new();
        for (column, coefficient) in coefficients {
            add_coefficient(&mut row, column, coefficient);
        }
        self.rows.push(Row {
            coefficients: row,
            rhs,
        });
    }

    /// Reduces the system and checks all equations for consistency.
    pub fn solve(mut self) -> Result<ReducedSystem<I, R>, InconsistentSystem> {
        let mut pivot_rows = BTreeMap::new();

        while let Some((index, column)) = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| {
                let (&column, _) = row.coefficients.first_key_value()?;
                Some((index, column))
            })
            .min_by_key(|&(index, column)| (column, self.rows[index].coefficients.len()))
        {
            let mut pivot = self.rows.swap_remove(index);
            let reciprocal = pivot.coefficients[&column].recip();
            for coefficient in pivot.coefficients.values_mut() {
                *coefficient = &*coefficient * &reciprocal;
            }
            pivot.rhs.scale(&reciprocal);

            for row in self.rows.iter_mut().chain(pivot_rows.values_mut()) {
                if let Some(factor) = row.coefficients.remove(&column) {
                    for (&other_column, coefficient) in &pivot.coefficients {
                        if other_column != column {
                            add_coefficient(
                                &mut row.coefficients,
                                other_column,
                                -(&factor * coefficient),
                            );
                        }
                    }
                    row.rhs.sub_scaled(&pivot.rhs, &factor);
                }
            }
            pivot_rows.insert(column, pivot);
        }

        if self.rows.iter().any(|row| !row.rhs.is_zero()) {
            return Err(InconsistentSystem);
        }
        Ok(ReducedSystem { pivot_rows })
    }
}

impl<I, R> ReducedSystem<I, R> {
    /// Returns the value of a variable if every solution gives it the same value.
    pub fn unique_value(&self, column: usize) -> Option<&R> {
        let row = self.pivot_rows.get(&column)?;
        (row.coefficients.len() == 1).then_some(&row.rhs)
    }
}

fn add_coefficient<I>(
    coefficients: &mut BTreeMap<usize, Ratio<I>>,
    column: usize,
    coefficient: Ratio<I>,
) where
    I: Integer + Clone,
{
    match coefficients.entry(column) {
        Entry::Occupied(mut entry) => {
            let sum = entry.get() + coefficient;
            if Zero::is_zero(&sum) {
                entry.remove();
            } else {
                entry.insert(sum);
            }
        }
        Entry::Vacant(entry) => {
            if !Zero::is_zero(&coefficient) {
                entry.insert(coefficient);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num::Rational64;

    #[test]
    fn finds_a_fractional_value_even_with_free_variables() {
        let mut solver = GaussianSolver::default();
        let integer = Rational64::from_integer;
        solver.add_equation([(0, integer(2)), (1, integer(1))], integer(4));
        solver.add_equation([(1, integer(1))], integer(3));
        solver.add_equation([(2, integer(1)), (3, integer(-1))], integer(0));

        let solution = solver.solve().unwrap();
        assert_eq!(solution.unique_value(0), Some(&Rational64::new(1, 2)));
        assert_eq!(solution.unique_value(2), None);
        assert_eq!(solution.unique_value(3), None);
    }

    #[test]
    fn detects_inconsistency_after_coefficients_cancel() {
        let mut solver = GaussianSolver::default();
        let integer = Rational64::from_integer;
        solver.add_equation([(0, integer(1))], integer(0));
        solver.add_equation([(0, integer(2)), (0, integer(-1))], integer(1));
        assert!(matches!(solver.solve(), Err(InconsistentSystem)));
    }
}
