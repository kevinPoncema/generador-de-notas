use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub trait ProgressReporter: Send {
    fn start(&mut self, label: &str, estimated_duration_s: f64);
    fn finish_success(&mut self, summary: &str);
    fn finish_error(&mut self, message: &str);
}

pub struct SimulatedProgressBar {
    width: usize,
    tick_interval: Duration,
    running: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl SimulatedProgressBar {
    pub fn new() -> Self {
        Self::with_options(30, Duration::from_millis(120))
    }

    pub fn with_options(width: usize, tick_interval: Duration) -> Self {
        Self {
            width: width.max(10),
            tick_interval,
            running: Arc::new(AtomicBool::new(false)),
            worker: None,
        }
    }

    fn stop_worker(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Default for SimulatedProgressBar {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SimulatedProgressBar {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

impl ProgressReporter for SimulatedProgressBar {
    fn start(&mut self, label: &str, estimated_duration_s: f64) {
        self.stop_worker();
        self.running.store(true, Ordering::SeqCst);

        let running = Arc::clone(&self.running);
        let width = self.width;
        let tick = self.tick_interval;
        let label = label.to_string();
        let time_constant = estimated_duration_s.max(1.5);

        self.worker = Some(std::thread::spawn(move || {
            let started_at = Instant::now();
            while running.load(Ordering::SeqCst) {
                let elapsed = started_at.elapsed().as_secs_f64();
                let percent = compute_simulated_percent(elapsed, time_constant);
                let line = render_bar(percent, width, &label);
                let mut stderr = io::stderr();
                let _ = write!(stderr, "\r{line}");
                let _ = stderr.flush();
                std::thread::sleep(tick);
            }
        }));
    }

    fn finish_success(&mut self, summary: &str) {
        self.stop_worker();
        let line = render_bar(100.0, self.width, summary);
        let mut stderr = io::stderr();
        let _ = writeln!(stderr, "\r{line}");
        let _ = stderr.flush();
    }

    fn finish_error(&mut self, message: &str) {
        self.stop_worker();
        let mut stderr = io::stderr();
        let _ = writeln!(stderr, "\r[ERROR] {message}");
        let _ = stderr.flush();
    }
}

pub fn compute_simulated_percent(elapsed_s: f64, estimated_duration_s: f64) -> f64 {
    if elapsed_s <= 0.0 {
        return 0.0;
    }
    let scale = estimated_duration_s.max(0.5);
    let ratio = 1.0 - (-elapsed_s / scale).exp();
    (ratio * 95.0).clamp(0.0, 95.0)
}

pub fn render_bar(percent: f64, width: usize, label: &str) -> String {
    let clamped = percent.clamp(0.0, 100.0);
    let filled = ((clamped / 100.0) * width as f64).round() as usize;
    let filled = filled.min(width);
    let empty = width.saturating_sub(filled);
    format!(
        "[{}{}] {:>3.0}% {}",
        "█".repeat(filled),
        "░".repeat(empty),
        clamped,
        label
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulated_curve_is_monotonic_and_capped_below_100() {
        let p0 = compute_simulated_percent(0.0, 10.0);
        let p1 = compute_simulated_percent(2.0, 10.0);
        let p2 = compute_simulated_percent(10.0, 10.0);
        let p3 = compute_simulated_percent(1_000.0, 10.0);

        assert_eq!(p0, 0.0);
        assert!(p1 > p0);
        assert!(p2 > p1);
        assert!(p3 <= 95.0);
        assert!(p3 > 94.0);
    }

    #[test]
    fn renders_expected_bar_boundaries() {
        let empty = render_bar(0.0, 10, "Iniciando");
        let full = render_bar(100.0, 10, "Listo");

        assert!(empty.contains("[░░░░░░░░░░]"));
        assert!(empty.contains("0%"));
        assert!(full.contains("[██████████]"));
        assert!(full.contains("100%"));
    }

    #[test]
    fn progress_bar_starts_and_stops_cleanly() {
        let mut bar = SimulatedProgressBar::with_options(12, Duration::from_millis(10));
        bar.start("Transcribiendo", 1.0);
        std::thread::sleep(Duration::from_millis(35));
        bar.finish_success("Completado");
        assert!(bar.worker.is_none());

        bar.start("Reintentando", 1.0);
        std::thread::sleep(Duration::from_millis(20));
        bar.finish_error("Fallo simulado");
        assert!(bar.worker.is_none());
    }
}
