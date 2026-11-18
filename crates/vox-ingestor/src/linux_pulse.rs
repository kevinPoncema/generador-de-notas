#![cfg(target_os = "linux")]

use anyhow::Result;
use libpulse_binding::sample::{Format, Spec};
use tracing::debug;
use vox_core::domain::{AudioCapturer, AudioChunk};

/// Capturador de audio en Linux mediante PulseAudio / PipeWire-Pulse filtrado por aplicación/PID.
pub struct PulseAudioCapturer {
    app_name: String,
    sample_spec: Spec,
}

impl PulseAudioCapturer {
    pub fn new(app_name: impl Into<String>) -> Result<Self> {
        let sample_spec = Spec {
            format: Format::F32le,
            channels: 2,
            rate: 48_000,
        };

        if !sample_spec.is_valid() {
            anyhow::bail!("Especificación de muestra PulseAudio inválida");
        }

        Ok(Self {
            app_name: app_name.into(),
            sample_spec,
        })
    }
}

impl AudioCapturer for PulseAudioCapturer {
    fn source_name(&self) -> &str {
        &self.app_name
    }

    fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
        debug!(
            app = %self.app_name,
            rate = self.sample_spec.rate,
            channels = self.sample_spec.channels,
            "PulseAudioCapturer listo para conectar sink-input por PID/app"
        );
        // TODO: Conectar mainloop de libpulse-binding, resolver sink-input por nombre/PID
        // y devolver buffers PCM f32 para resampling a 16kHz Mono con vox_core::dsp.
        Ok(None)
    }
}
