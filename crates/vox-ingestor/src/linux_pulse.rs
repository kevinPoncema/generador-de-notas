#![cfg(target_os = "linux")]

use anyhow::{anyhow, Context, Result};
use libpulse_binding::callbacks::ListResult;
use libpulse_binding::context::{Context as PulseContext, FlagSet as ContextFlagSet, State as ContextState};
use libpulse_binding::def::BufferAttr;
use libpulse_binding::mainloop::standard::{IterateResult, Mainloop};
use libpulse_binding::operation::{Operation, State as OperationState};
use libpulse_binding::proplist::properties;
use libpulse_binding::sample::{Format, Spec};
use libpulse_binding::stream::Direction;
use libpulse_simple_binding::Simple;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use vox_core::domain::{AudioCapturer, AudioChunk};

use crate::source::CaptureSource;

const CAPTURE_SAMPLE_RATE: u32 = 48_000;
const CAPTURE_CHANNELS: u8 = 2;
const CHUNK_DURATION_MS: usize = 100;
const DEFAULT_SYSTEM_MONITOR: &str = "@DEFAULT_MONITOR@";
const MAX_MIC_BUFFER_SAMPLES: usize = CAPTURE_SAMPLE_RATE as usize * CAPTURE_CHANNELS as usize / 2;

struct AppIsolationGuard {
    moved_inputs: Vec<(u32, u32)>,
    loopback_module_id: Option<u32>,
    null_sink_module_id: Option<u32>,
}

impl Drop for AppIsolationGuard {
    fn drop(&mut self) {
        let _ = restore_pulse_routing(
            &self.moved_inputs,
            self.loopback_module_id,
            self.null_sink_module_id,
        );
    }
}

struct MicMixer {
    buffer: Arc<Mutex<VecDeque<f32>>>,
    running: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl MicMixer {
    fn start(spec: Spec, bytes_per_chunk: usize) -> Result<Self> {
        let buffer_attr = BufferAttr {
            maxlength: u32::MAX,
            tlength: u32::MAX,
            prebuf: u32::MAX,
            minreq: u32::MAX,
            fragsize: bytes_per_chunk as u32,
        };

        let mic_stream = Simple::new(
            None,
            "vox-ingestor-mic",
            Direction::Record,
            None,
            "microphone-capture",
            &spec,
            None,
            Some(&buffer_attr),
        )
        .map_err(|err| anyhow!("No se pudo abrir el micrófono por defecto en PulseAudio/PipeWire: {err}"))?;

        let buffer = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_MIC_BUFFER_SAMPLES)));
        let running = Arc::new(AtomicBool::new(true));

        let buf_ref = Arc::clone(&buffer);
        let run_ref = Arc::clone(&running);

        let worker = std::thread::spawn(move || {
            let mut raw = vec![0_u8; bytes_per_chunk];
            while run_ref.load(Ordering::Relaxed) {
                if mic_stream.read(&mut raw).is_err() {
                    break;
                }
                if let Ok(mut queue) = buf_ref.lock() {
                    for chunk in raw.chunks_exact(4) {
                        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if queue.len() >= MAX_MIC_BUFFER_SAMPLES {
                            queue.pop_front();
                        }
                        queue.push_back(sample);
                    }
                }
            }
        });

        Ok(Self {
            buffer,
            running,
            worker: Some(worker),
        })
    }

    fn drain_samples(&self, count: usize) -> Vec<f32> {
        let Ok(mut queue) = self.buffer.lock() else {
            return Vec::new();
        };
        let available = queue.len().min(count);
        queue.drain(..available).collect()
    }
}

impl Drop for MicMixer {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        let _ = self.worker.take();
    }
}

pub struct PulseAudioCapturer {
    source: CaptureSource,
    stream: Simple,
    byte_buffer: Vec<u8>,
    mic_mixer: Option<MicMixer>,
    _isolation_guard: Option<AppIsolationGuard>,
}

impl PulseAudioCapturer {
    pub fn new(source: CaptureSource, with_mic: bool) -> Result<Self> {
        let (device_name, isolation_guard) = match &source {
            CaptureSource::System => (DEFAULT_SYSTEM_MONITOR.to_string(), None),
            CaptureSource::App(app_name) => {
                let (monitor_device, guard) = setup_app_isolation(app_name)?;
                (monitor_device, Some(guard))
            }
        };

        let spec = Spec {
            format: Format::F32le,
            channels: CAPTURE_CHANNELS,
            rate: CAPTURE_SAMPLE_RATE,
        };
        if !spec.is_valid() {
            return Err(anyhow!("Especificación PulseAudio inválida"));
        }

        let frames_per_chunk = (CAPTURE_SAMPLE_RATE as usize * CHUNK_DURATION_MS) / 1_000;
        let bytes_per_chunk = frames_per_chunk * CAPTURE_CHANNELS as usize * std::mem::size_of::<f32>();

        let buffer_attr = BufferAttr {
            maxlength: u32::MAX,
            tlength: u32::MAX,
            prebuf: u32::MAX,
            minreq: u32::MAX,
            fragsize: bytes_per_chunk as u32,
        };

        let stream = Simple::new(
            None,
            "vox-ingestor",
            Direction::Record,
            Some(&device_name),
            &source.to_string(),
            &spec,
            None,
            Some(&buffer_attr),
        )
        .map_err(|err| {
            anyhow!(
                "No se pudo abrir el flujo de captura PulseAudio/PipeWire en '{device_name}': {err}"
            )
        })?;

        let mic_mixer = if with_mic {
            Some(MicMixer::start(spec, bytes_per_chunk)?)
        } else {
            None
        };

        Ok(Self {
            source,
            stream,
            byte_buffer: vec![0_u8; bytes_per_chunk],
            mic_mixer,
            _isolation_guard: isolation_guard,
        })
    }
}

impl AudioCapturer for PulseAudioCapturer {
    fn source_name(&self) -> &str {
        match &self.source {
            CaptureSource::System => "system",
            CaptureSource::App(name) => name.as_str(),
        }
    }

    fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
        self.stream
            .read(&mut self.byte_buffer)
            .map_err(|err| anyhow!("Error leyendo audio de PulseAudio/PipeWire: {err}"))?;

        let primary_samples: Vec<f32> = self
            .byte_buffer
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .collect();

        let samples = match &self.mic_mixer {
            Some(mic) => {
                let mic_samples = mic.drain_samples(primary_samples.len());
                mix_pcm_samples(&primary_samples, &mic_samples)
            }
            None => primary_samples,
        };

        Ok(Some(AudioChunk {
            sample_rate: CAPTURE_SAMPLE_RATE,
            channels: CAPTURE_CHANNELS as u16,
            samples,
        }))
    }
}

pub fn mix_pcm_samples(primary: &[f32], secondary: &[f32]) -> Vec<f32> {
    primary
        .iter()
        .enumerate()
        .map(|(idx, &sample)| {
            let extra = secondary.get(idx).copied().unwrap_or(0.0);
            (sample + extra).clamp(-1.0, 1.0)
        })
        .collect()
}

fn connect_pulse_context() -> Result<(Mainloop, PulseContext)> {
    let mut mainloop = Mainloop::new().ok_or_else(|| anyhow!("No se pudo inicializar Mainloop PulseAudio"))?;
    let mut context = PulseContext::new(&mainloop, "vox-ingestor-control")
        .ok_or_else(|| anyhow!("No se pudo crear Context PulseAudio"))?;

    context
        .connect(None, ContextFlagSet::NOFLAGS, None)
        .map_err(|err| anyhow!("Error conectando a PulseAudio/PipeWire: {err}"))?;

    loop {
        match mainloop.iterate(true) {
            IterateResult::Quit(_) | IterateResult::Err(_) => {
                return Err(anyhow!("Falló el bucle de conexión de PulseAudio/PipeWire"));
            }
            IterateResult::Success(_) => {}
        }

        match context.get_state() {
            ContextState::Ready => return Ok((mainloop, context)),
            ContextState::Failed | ContextState::Terminated => {
                return Err(anyhow!("La conexión con PulseAudio/PipeWire falló o terminó"));
            }
            _ => {}
        }
    }
}

fn wait_for_operation<T: ?Sized>(mainloop: &mut Mainloop, op: Operation<T>) -> Result<()> {
    while op.get_state() == OperationState::Running {
        match mainloop.iterate(true) {
            IterateResult::Quit(_) | IterateResult::Err(_) => {
                return Err(anyhow!("Error esperando operación de PulseAudio/PipeWire"));
            }
            IterateResult::Success(_) => {}
        }
    }
    Ok(())
}

fn query_default_sink(mainloop: &mut Mainloop, context: &PulseContext) -> Result<String> {
    let sink_name: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let sink_ref = Rc::clone(&sink_name);

    let op = context.introspect().get_server_info(move |info| {
        if let Some(ref default_sink) = info.default_sink_name {
            *sink_ref.borrow_mut() = Some(default_sink.to_string());
        }
    });
    wait_for_operation(mainloop, op)?;

    let resolved = sink_name.borrow().clone();
    resolved.ok_or_else(|| anyhow!("No se pudo determinar el dispositivo de salida por defecto"))
}

fn find_matching_sink_inputs(
    mainloop: &mut Mainloop,
    context: &PulseContext,
    app_filter: &str,
) -> Result<Vec<(u32, u32)>> {
    let target = app_filter.to_ascii_lowercase();
    let matches: Rc<RefCell<Vec<(u32, u32)>>> = Rc::new(RefCell::new(Vec::new()));
    let matches_ref = Rc::clone(&matches);

    let op = context.introspect().get_sink_input_info_list(move |item| {
        if let ListResult::Item(info) = item {
            let candidates = [
                info.proplist.get_str(properties::APPLICATION_NAME),
                info.proplist.get_str(properties::APPLICATION_PROCESS_BINARY),
                info.proplist.get_str(properties::MEDIA_NAME),
            ];
            let matched = candidates
                .into_iter()
                .flatten()
                .any(|value| value.to_ascii_lowercase().contains(&target));

            if matched {
                matches_ref.borrow_mut().push((info.index, info.sink));
            }
        }
    });
    wait_for_operation(mainloop, op)?;

    let found = matches.borrow().clone();
    Ok(found)
}

fn load_pulse_module(
    mainloop: &mut Mainloop,
    context: &PulseContext,
    module_name: &str,
    args: &str,
) -> Result<u32> {
    let loaded_id: Rc<RefCell<Option<u32>>> = Rc::new(RefCell::new(None));
    let id_ref = Rc::clone(&loaded_id);

    let mut introspector = context.introspect();
    let op = introspector.load_module(module_name, args, move |module_index| {
        *id_ref.borrow_mut() = Some(module_index);
    });
    wait_for_operation(mainloop, op)?;

    let module_id = *loaded_id.borrow();
    module_id.with_context(|| format!("No se pudo cargar el módulo PulseAudio '{module_name}'"))
}

fn setup_app_isolation(app_name: &str) -> Result<(String, AppIsolationGuard)> {
    let (mut mainloop, context) = connect_pulse_context()?;
    let default_sink = query_default_sink(&mut mainloop, &context)?;
    let matching_inputs = find_matching_sink_inputs(&mut mainloop, &context, app_name)?;

    if matching_inputs.is_empty() {
        return Err(anyhow!(
            "No se encontró ninguna aplicación activa reproduciendo audio que coincida con '{app_name}'. Asegúrate de que esté reproduciendo sonido o usa '--source system'."
        ));
    }

    let virtual_sink = format!("vox_pipe_{}", std::process::id());
    let null_args = format!(
        "sink_name={virtual_sink} sink_properties=device.description=vox-pipe-{app_name}"
    );
    let null_sink_id = load_pulse_module(&mut mainloop, &context, "module-null-sink", &null_args)?;

    let monitor_device = format!("{virtual_sink}.monitor");
    let loopback_args = format!("source={monitor_device} sink={default_sink}");
    let loopback_id = match load_pulse_module(&mut mainloop, &context, "module-loopback", &loopback_args) {
        Ok(id) => id,
        Err(err) => {
            let _ = restore_pulse_routing(&[], None, Some(null_sink_id));
            return Err(err);
        }
    };

    let mut moved_inputs = Vec::new();
    let mut introspector = context.introspect();
    for &(input_idx, original_sink_idx) in &matching_inputs {
        let op = introspector.move_sink_input_by_name(input_idx, &virtual_sink, None);
        if let Err(err) = wait_for_operation(&mut mainloop, op) {
            let _ = restore_pulse_routing(&moved_inputs, Some(loopback_id), Some(null_sink_id));
            return Err(err);
        }
        moved_inputs.push((input_idx, original_sink_idx));
    }

    let guard = AppIsolationGuard {
        moved_inputs,
        loopback_module_id: Some(loopback_id),
        null_sink_module_id: Some(null_sink_id),
    };

    Ok((monitor_device, guard))
}

fn restore_pulse_routing(
    moved_inputs: &[(u32, u32)],
    loopback_module_id: Option<u32>,
    null_sink_module_id: Option<u32>,
) -> Result<()> {
    let (mut mainloop, context) = connect_pulse_context()?;
    let mut introspector = context.introspect();

    for &(input_idx, original_sink_idx) in moved_inputs {
        let op = introspector.move_sink_input_by_index(input_idx, original_sink_idx, None);
        let _ = wait_for_operation(&mut mainloop, op);
    }

    if let Some(id) = loopback_module_id {
        let op = introspector.unload_module(id, |_| {});
        let _ = wait_for_operation(&mut mainloop, op);
    }

    if let Some(id) = null_sink_module_id {
        let op = introspector.unload_module(id, |_| {});
        let _ = wait_for_operation(&mut mainloop, op);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_primary_and_mic_samples_with_clipping_protection() {
        let primary = vec![0.4, 0.8, -0.7, 0.2];
        let mic = vec![0.3, 0.6, -0.6];
        let mixed = mix_pcm_samples(&primary, &mic);

        assert!((mixed[0] - 0.7).abs() < 1e-6);
        assert_eq!(mixed[1], 1.0);
        assert_eq!(mixed[2], -1.0);
        assert!((mixed[3] - 0.2).abs() < 1e-6);
    }
}
