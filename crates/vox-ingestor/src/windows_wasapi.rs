#![cfg(target_os = "windows")]

use anyhow::{anyhow, Result};
use vox_core::domain::{AudioCapturer, AudioChunk};

use crate::source::CaptureSource;

pub struct WasapiLoopbackCapturer {
    source: CaptureSource,
}

impl WasapiLoopbackCapturer {
    pub fn new(source: CaptureSource, _with_mic: bool) -> Result<Self> {
        Ok(Self { source })
    }
}

impl AudioCapturer for WasapiLoopbackCapturer {
    fn source_name(&self) -> &str {
        match &self.source {
            CaptureSource::System => "system",
            CaptureSource::App(name) => name.as_str(),
        }
    }

    fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
        Err(anyhow!(
            "Captura WASAPI aún no implementada para '{}'",
            self.source
        ))
    }
}
