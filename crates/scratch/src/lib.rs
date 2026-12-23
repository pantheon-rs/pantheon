//! Throwaway: proves that `ci-pass` blocks on one failing matrix job.

#[cfg(test)]
mod tests {
    #[test]
    fn fails() {
        assert_eq!(1, 2);
    }
}
