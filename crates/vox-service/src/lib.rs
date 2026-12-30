pub mod audio_file;
pub mod chunking;
pub mod error;
pub mod llm_chain;
pub mod note_service;
pub mod obsidian;
pub mod openrouter_stt;
pub mod parser;
pub mod prompt;
pub mod silence;
pub mod transcription_service;
pub mod translator;

#[cfg(feature = "whisper")]
pub mod whisper;

pub use audio_file::{inspect_wav_metadata, load_wav_as_16khz_mono, WavMetadata};
pub use chunking::{split_transcript_for_map_reduce, ChunkingConfig};
pub use error::ServiceError;
pub use llm_chain::{parse_provider_order, LlmChain, LlmError, LlmSynthesizer};
pub use note_service::{NoteSynthesisService, SynthesizeNoteInput, SynthesizedNoteOutput};
pub use obsidian::{
    read_vault_note_content, NoteWriter, ObsidianNoteWriter, WriteMode, WriteNoteContext,
    WrittenNote,
};
pub use openrouter_stt::{
    AudioTranscriptionOutput, OpenRouterSttConfig, OpenRouterSttService, TranscribeProviderMode,
};
pub use parser::{parse_llm_notes, ParsedNote};
pub use prompt::{
    build_chunk_extraction_prompt, build_reduce_synthesis_prompt, build_synthesis_prompt,
    SynthesisPrompt,
};
pub use silence::{
    compact_silence_with_time_map, format_centiseconds_hms, CompactedAudio, SilenceFilterConfig,
    TimeMapSegment,
};
pub use transcription_service::TranscriptionService;
#[cfg(feature = "whisper")]
pub use transcription_service::lazy::{HybridTranscriptionService, LazyWhisperService};
pub use translator::LocalTranslator;
#[cfg(feature = "whisper")]
pub use whisper::{
    compiled_gpu_backend, normalize_whisper_language, resolve_default_language,
    resolve_default_threads, GpuMode, WhisperBackend, WhisperConfig, WhisperTranscriber,
};
