use std::fmt;

#[derive(Debug)]
pub enum MobError {
    /// The backend cannot run this op / qtype; the scheduler falls back to another backend (usually CPU).
    Unsupported(String),
    Io(std::io::Error),
    OutOfMemory { requested: usize, budget: usize },
    Other(String),
}

impl fmt::Display for MobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MobError::Unsupported(s) => write!(f, "unsupported: {s}"),
            MobError::Io(e) => write!(f, "io: {e}"),
            MobError::OutOfMemory { requested, budget } => write!(f, "out of memory: {requested} B requested, budget {budget} B"),
            MobError::Other(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for MobError {}
impl From<std::io::Error> for MobError {
    fn from(e: std::io::Error) -> Self {
        MobError::Io(e)
    }
}
impl From<String> for MobError {
    fn from(s: String) -> Self {
        MobError::Other(s)
    }
}
impl From<&str> for MobError {
    fn from(s: &str) -> Self {
        MobError::Other(s.to_string())
    }
}

pub type Result<T> = std::result::Result<T, MobError>;

#[macro_export]
macro_rules! bail {
    ($($t:tt)*) => { return Err($crate::error::MobError::Other(format!($($t)*))) };
}
