#![cfg(target_os = "windows")]

use anyhow::Result;
use tracing::debug;
use vox_core::domain::{AudioCapturer, AudioChunk};

/// Capturador de audio en Windows mediante WASAPI Process Loopback por PID.
pub struct WasapiLoopbackCapturer {
    app_name: String,
}

impl WasapiLoopbackCapturer {
    pub fn new(app_name: impl Into<String>) -> Result<Self> {
        Ok(Self {
            app_name: app_name.into(),
        })
    }
}

impl AudioCapturer for WasapiLoopbackCapturer {
    fn source_name(&self) -> &str {
        &self.app_name
    }

    fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
        debug!(
            app = %self.app_name,
            "WasapiLoopbackCapturer listo para activar AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK"
        );
        // TODO: Implementar ActivateAudioInterfaceAsync con AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS.
        Ok(None)
    }
}
