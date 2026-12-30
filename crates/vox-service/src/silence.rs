use vox_core::dsp::{is_silence, TARGET_SAMPLE_RATE};

/// Configuración del filtro de silencios previo a transcripción (en memoria, sin modificar el WAV).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SilenceFilterConfig {
    pub enabled: bool,
    pub rms_threshold: f32,
    pub frame_ms: usize,
    pub pre_roll_frames: usize,
    pub post_roll_frames: usize,
}

impl Default for SilenceFilterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            rms_threshold: 0.008,
            frame_ms: 100,
            pre_roll_frames: 3,
            post_roll_frames: 6,
        }
    }
}

impl SilenceFilterConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("WHISPER_FILTER_SILENCE") {
            let v = raw.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "false" | "0" | "no" | "off") {
                cfg.enabled = false;
            }
        }
        cfg
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeMapSegment {
    pub compacted_start_sample: usize,
    pub original_start_sample: usize,
    pub len_samples: usize,
}

/// Resultado de compactar silencios largos preservando el mapeo exacto al reloj del audio original.
#[derive(Debug, Clone)]
pub struct CompactedAudio {
    pub samples: Vec<f32>,
    pub original_len_samples: usize,
    pub segments: Vec<TimeMapSegment>,
}

impl CompactedAudio {
    pub fn removed_seconds(&self) -> f64 {
        let removed = self.original_len_samples.saturating_sub(self.samples.len());
        removed as f64 / TARGET_SAMPLE_RATE as f64
    }

    /// Remapea un timestamp en centisegundos del audio compactado al timestamp real del WAV original.
    pub fn map_centiseconds_to_original(&self, compacted_cs: i64) -> i64 {
        if self.segments.is_empty() {
            return compacted_cs.max(0);
        }
        let target_sample =
            ((compacted_cs.max(0) as u64) * (TARGET_SAMPLE_RATE as u64) / 100) as usize;

        let idx = match self
            .segments
            .binary_search_by_key(&target_sample, |s| s.compacted_start_sample)
        {
            Ok(exact) => exact,
            Err(0) => 0,
            Err(pos) => pos - 1,
        };

        let seg = self.segments[idx];
        let offset = target_sample
            .saturating_sub(seg.compacted_start_sample)
            .min(seg.len_samples);
        let original_sample = seg.original_start_sample + offset;
        ((original_sample as u64) * 100 / (TARGET_SAMPLE_RATE as u64)) as i64
    }
}

/// Elimina silencios prolongados en memoria antes de transcribir y construye un mapa de offsets
/// para que todos los timestamps `[HH:MM:SS]` sigan coincidiendo con el audio WAV original.
pub fn compact_silence_with_time_map(
    samples: Vec<f32>,
    config: SilenceFilterConfig,
) -> CompactedAudio {
    let original_len = samples.len();
    if !config.enabled || original_len == 0 {
        return CompactedAudio {
            samples,
            original_len_samples: original_len,
            segments: vec![TimeMapSegment {
                compacted_start_sample: 0,
                original_start_sample: 0,
                len_samples: original_len,
            }],
        };
    }

    let frame_samples = ((TARGET_SAMPLE_RATE as usize) * config.frame_ms.max(20) / 1_000).max(1);
    let num_frames = original_len.div_ceil(frame_samples);
    let mut voice_frames = vec![false; num_frames];

    for (i, chunk) in samples.chunks(frame_samples).enumerate() {
        if !is_silence(chunk, config.rms_threshold) {
            voice_frames[i] = true;
        }
    }

    let mut keep_frames = vec![false; num_frames];
    for (i, &is_voice) in voice_frames.iter().enumerate() {
        if is_voice {
            let start = i.saturating_sub(config.pre_roll_frames);
            let end = (i + config.post_roll_frames + 1).min(num_frames);
            for slot in &mut keep_frames[start..end] {
                *slot = true;
            }
        }
    }

    if keep_frames.iter().all(|&k| k) {
        return CompactedAudio {
            samples,
            original_len_samples: original_len,
            segments: vec![TimeMapSegment {
                compacted_start_sample: 0,
                original_start_sample: 0,
                len_samples: original_len,
            }],
        };
    }

    if keep_frames.iter().all(|&k| !k) {
        return CompactedAudio {
            samples: Vec::new(),
            original_len_samples: original_len,
            segments: Vec::new(),
        };
    }

    let kept_frames_count = keep_frames.iter().filter(|&&k| k).count();
    let mut compacted = Vec::with_capacity((kept_frames_count * frame_samples).min(original_len));
    let mut segments = Vec::new();

    let mut frame_idx = 0usize;
    while frame_idx < num_frames {
        if !keep_frames[frame_idx] {
            frame_idx += 1;
            continue;
        }
        let run_start_frame = frame_idx;
        while frame_idx < num_frames && keep_frames[frame_idx] {
            frame_idx += 1;
        }
        let orig_start = run_start_frame * frame_samples;
        let orig_end = (frame_idx * frame_samples).min(original_len);
        let len = orig_end - orig_start;
        let compacted_start = compacted.len();
        compacted.extend_from_slice(&samples[orig_start..orig_end]);
        segments.push(TimeMapSegment {
            compacted_start_sample: compacted_start,
            original_start_sample: orig_start,
            len_samples: len,
        });
    }

    drop(samples);

    CompactedAudio {
        samples: compacted,
        original_len_samples: original_len,
        segments,
    }
}

/// Convierte timestamps en centisegundos (10ms) al formato `HH:MM:SS`.
pub fn format_centiseconds_hms(centiseconds: i64) -> String {
    let total_secs = (centiseconds.max(0)) / 100;
    let hours = total_secs / 3_600;
    let minutes = (total_secs % 3_600) / 60;
    let seconds = total_secs % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_centiseconds_hms() {
        assert_eq!(format_centiseconds_hms(0), "00:00:00");
        assert_eq!(format_centiseconds_hms(500), "00:00:05");
        assert_eq!(format_centiseconds_hms(72_400), "00:12:04");
        assert_eq!(format_centiseconds_hms(366_100), "01:01:01");
    }

    #[test]
    fn compacts_long_silence_and_remaps_timestamps_back_to_original_audio() {
        let sr = TARGET_SAMPLE_RATE as usize;
        let mut pcm = Vec::with_capacity(14 * sr);
        pcm.extend(std::iter::repeat_n(0.3_f32, 2 * sr));
        pcm.extend(std::iter::repeat_n(0.0_f32, 10 * sr));
        pcm.extend(std::iter::repeat_n(0.3_f32, 2 * sr));

        let compacted = compact_silence_with_time_map(
            pcm,
            SilenceFilterConfig {
                enabled: true,
                rms_threshold: 0.01,
                frame_ms: 100,
                pre_roll_frames: 2,
                post_roll_frames: 2,
            },
        );

        assert_eq!(compacted.segments.len(), 2);
        assert!(compacted.removed_seconds() > 9.0);
        assert_eq!(compacted.map_centiseconds_to_original(100), 100);

        let second_start_cs =
            (compacted.segments[1].compacted_start_sample as i64 * 100) / sr as i64;
        assert_eq!(compacted.map_centiseconds_to_original(second_start_cs), 1180);
        assert_eq!(
            compacted.map_centiseconds_to_original(second_start_cs + 20),
            1200
        );
    }
}
