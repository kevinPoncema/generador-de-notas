use std::fmt;

/// Error de negocio desacoplado de cualquier sistema de colas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceError {
    /// Fallo temporal que un consumidor de colas puede reintentar (ej. HTTP 429, 5xx, timeout).
    Retryable(String),
    /// Fallo definitivo que no debe reintentarse automáticamente (ej. 401, perfil faltante, archivo ausente).
    Fatal(String),
}

impl ServiceError {
    pub fn retryable(msg: impl Into<String>) -> Self {
        Self::Retryable(msg.into())
    }

    pub fn fatal(msg: impl Into<String>) -> Self {
        Self::Fatal(msg.into())
    }

    pub fn message(&self) -> &str {
        match self {
            ServiceError::Retryable(msg) | ServiceError::Fatal(msg) => msg,
        }
    }

    pub fn is_retryable(&self) -> bool {
        matches!(self, ServiceError::Retryable(_))
    }
}

impl fmt::Display for ServiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for ServiceError {}
