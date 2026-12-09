use simd_paddle_ocr_rs::{
    OcrModelSet, OcrPlan, OcrRequest, RunOptions,
    detector::DetectorOptions,
    image::{ImageView, PixelFormat},
};
use std::{
    error::Error,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
};

const USAGE: &str = "Usage: digup-ocr --models-dir PATH [--threads N] IMAGE\n\
       digup-ocr --daemon --models-dir PATH [--threads N] [--workers N] [--detector-limit N]\n\
Reads JPEG or PNG images and writes recognized text. In daemon mode, requests are UTF-8\n\
JSON lines ({\"id\":1,\"paths\":[...]}) on stdin and answers are JSON lines on stdout.\n\
Model files are local; nothing is downloaded or sent anywhere.";

struct Args {
    image: Option<PathBuf>,
    models: PathBuf,
    threads: Option<usize>,
    workers: usize,
    detector_limit: Option<usize>,
    daemon: bool,
}

fn parse_args() -> Result<Option<Args>, Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut models = None::<PathBuf>;
    let mut threads = None;
    let mut workers = None::<usize>;
    let mut detector_limit = None::<usize>;
    let mut image = None::<PathBuf>;
    let mut daemon = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--daemon") => daemon = true,
            Some("--models-dir") => {
                let value = args.next().ok_or("--models-dir requires a value")?;
                models = Some(value.into());
            }
            Some("--threads") => {
                let value = args.next().ok_or("--threads requires a value")?;
                threads = Some(parse_count(&value, "--threads")?);
            }
            Some("--workers") => {
                let value = args.next().ok_or("--workers requires a value")?;
                workers = Some(parse_count(&value, "--workers")?);
            }
            Some("--detector-limit") => {
                let value = args.next().ok_or("--detector-limit requires a value")?;
                detector_limit = Some(parse_detector_limit(&value)?);
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown option: {flag}").into());
            }
            _ => {
                if image.replace(arg.into()).is_some() {
                    return Err("exactly one image path is accepted".into());
                }
            }
        }
    }
    if daemon == image.is_some() {
        return Err("use either --daemon or exactly one image path".into());
    }
    Ok(Some(Args {
        image,
        models: models.ok_or("--models-dir is required")?,
        threads,
        workers: workers.unwrap_or(2).clamp(1, 32),
        detector_limit: detector_limit.or_else(|| {
            std::env::var("DIGUP_OCR_DETECTOR_LIMIT")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|limit| (32..=4096).contains(limit))
        }),
        daemon,
    }))
}

fn parse_count(value: &std::ffi::OsStr, name: &str) -> Result<usize, Box<dyn Error>> {
    let text = value
        .to_str()
        .ok_or_else(|| format!("{name} must be a positive integer"))?;
    let count: usize = text.parse()?;
    if !(1..=1024).contains(&count) {
        return Err(format!("{name} must be within 1..=1024").into());
    }
    Ok(count)
}

fn parse_detector_limit(value: &std::ffi::OsStr) -> Result<usize, Box<dyn Error>> {
    let text = value
        .to_str()
        .ok_or("--detector-limit must be a positive integer")?;
    let limit: usize = text.parse()?;
    if !(32..=4096).contains(&limit) {
        return Err("--detector-limit must be within 32..=4096".into());
    }
    Ok(limit)
}

fn plan(
    models: PathBuf,
    threads: Option<usize>,
    detector_limit: Option<usize>,
) -> Result<OcrPlan, Box<dyn Error>> {
    // Tiny detection plus small recognition is the product default: detection cost drops sharply,
    // while the small recognizer keeps the full traditional/multilingual dictionary. The small-detector
    // name remains accepted so older development checkouts and packaged model folders still work.
    let tiny_detector = models.join("tiny_det.onnx");
    let uses_tiny_detector = tiny_detector.exists();
    let detector = if uses_tiny_detector {
        tiny_detector
    } else {
        models.join("small_det.onnx")
    };
    let models = OcrModelSet::from_paths(
        detector,
        models.join("small_rec.onnx"),
        models.join("rec_keys.txt"),
        None,
    )?;
    let mut builder = models.builder().direction_classification(false);
    if let Some(threads) = threads {
        builder = builder.cpu_context(std::sync::Arc::new(
            simd_paddle_ocr_rs::cpu::CpuContext::new(threads)?,
        ));
    }
    // 640 is the measured product default for the tiny detector: larger inputs split short
    // screenshot titles and punctuation into noisy fragments. Hard small-text character error stays
    // within about a tenth of a percentage point of the small detector, while clean screenshot/scan
    // text is exact. The legacy small-detector fallback keeps its upstream input size.
    let mut detector = DetectorOptions::default();
    detector.limit_side_length =
        detector_limit.unwrap_or(if uses_tiny_detector { 640 } else { 960 });
    builder = builder.detector_options(detector);
    Ok(builder.build()?)
}

fn decode(path: &Path) -> Result<image::RgbImage, Box<dyn Error>> {
    // Errors travel inside the daemon protocol and may be captured by a caller someday. Keep user paths out of
    // them; results stay positional, so the caller already knows which input failed.
    Ok(image::ImageReader::open(path)
        .map_err(|error| format!("open image: {error}"))?
        .with_guessed_format()?
        .decode()
        .map_err(|error| format!("decode image: {error}"))?
        .to_rgb8())
}

fn recognize(request: &mut OcrRequest, path: &Path) -> Result<String, String> {
    (|| -> Result<String, Box<dyn Error>> {
        let pixels = decode(path)?;
        let input = ImageView::new(
            pixels.as_raw(),
            pixels.width() as usize,
            pixels.height() as usize,
            0,
            PixelFormat::Rgb24,
        )?;
        Ok(request.run(input, RunOptions::default())?.text.to_string())
    })()
    .map_err(|error| error.to_string())
}

struct RequestPool {
    plan: OcrPlan,
    idle: Mutex<Vec<OcrRequest>>,
}

impl RequestPool {
    fn new(plan: OcrPlan) -> Self {
        Self {
            plan,
            idle: Mutex::new(Vec::new()),
        }
    }

    fn recognize(&self, path: &Path) -> Result<String, String> {
        let request = match self.idle.lock() {
            Ok(mut idle) => idle.pop(),
            Err(_) => None,
        };
        let mut request = match request {
            Some(request) => request,
            None => match self.plan.request() {
                Ok(request) => request,
                Err(error) => return Err(error.to_string()),
            },
        };
        let result = recognize(&mut request, path);
        if let Ok(mut idle) = self.idle.lock() {
            idle.push(request);
        }
        result
    }
}

#[derive(serde::Deserialize)]
struct BatchRequest {
    id: Option<serde_json::Value>,
    path: Option<String>,
    paths: Option<Vec<String>>,
}

#[derive(serde::Serialize)]
struct BatchItem {
    // Results stay positional: the path doesn't need to travel back over the wire at all.
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(serde::Serialize)]
struct BatchResponse {
    id: serde_json::Value,
    results: Vec<BatchItem>,
}

fn recognize_batch(pool: &Arc<RequestPool>, paths: &[String], workers: usize) -> Vec<BatchItem> {
    if paths.len() == 1 || workers == 1 {
        return paths
            .iter()
            .map(|path| item(pool.recognize(Path::new(path))))
            .collect();
    }
    let mut indexed = Vec::new();
    let jobs: Vec<(usize, &String)> = paths.iter().enumerate().collect();
    for chunk in jobs.chunks(workers) {
        let (send, receive) = mpsc::channel();
        std::thread::scope(|scope| {
            for &(index, path) in chunk {
                let send = send.clone();
                let pool = Arc::clone(pool);
                let path = path.clone();
                scope.spawn(move || {
                    let result = pool.recognize(Path::new(&path));
                    let _ = send.send((index, item(result)));
                });
            }
        });
        drop(send);
        for _ in 0..chunk.len() {
            if let Ok(done) = receive.recv() {
                indexed.push(done);
            }
        }
    }
    indexed.sort_by_key(|(index, _)| *index);
    indexed.into_iter().map(|(_, item)| item).collect()
}

fn item(result: Result<String, String>) -> BatchItem {
    match result {
        Ok(text) => BatchItem {
            text: Some(text),
            error: None,
        },
        Err(error) => BatchItem {
            text: None,
            error: Some(error),
        },
    }
}

fn serve(plan: OcrPlan, workers: usize) -> Result<(), Box<dyn Error>> {
    let pool = Arc::new(RequestPool::new(plan));
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        loop {
            let mut line = String::new();
            let read = input.read_line(&mut line);
            let done = matches!(read, Ok(0) | Err(_));
            if send.send((read, line)).is_err() || done {
                break;
            }
        }
    });
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    loop {
        // A resident process costs roughly 65 MB while a cold start is only about a tenth of a second,
        // so don't keep the models mapped through long indexing idle gaps.
        let (read, line) = match receive.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(input) => input,
            Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                return Ok(());
            }
        };
        if read? == 0 {
            return Ok(()); // the indexing helper exits when its parent closes stdin
        }
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<BatchRequest>(&line) {
            Ok(request) => {
                let mut paths = request.paths.unwrap_or_default();
                if let Some(path) = request.path {
                    paths.push(path);
                }
                let results = recognize_batch(&pool, &paths, workers);
                serde_json::to_string(&BatchResponse {
                    id: request.id.unwrap_or(serde_json::Value::Null),
                    results,
                })?
            }
            Err(error) => format!(
                "{{\"id\":null,\"error\":{}}}",
                serde_json::to_string(&error.to_string())?
            ),
        };
        output.write_all(response.as_bytes())?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(args) = parse_args()? else {
        println!("{USAGE}");
        return Ok(());
    };
    let plan = plan(args.models, args.threads, args.detector_limit)?;
    if args.daemon {
        return serve(plan, args.workers);
    }
    let path = args.image.ok_or("an image path is required")?;
    let mut request = plan.request()?;
    let text =
        recognize(&mut request, &path).map_err(|error| -> Box<dyn Error> { error.into() })?;
    println!("{text}");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("digup-ocr: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_errors_do_not_include_the_user_path() {
        let path = Path::new("/home/alice/private/missing-image.png");
        let error = match decode(path) {
            Ok(_) => panic!("a missing image should not decode"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("open image"));
        assert!(!error.contains("/home/alice"));
        assert!(!error.contains("missing-image.png"));
    }

    #[test]
    fn batch_items_stay_positional_without_echoing_paths() {
        let json = serde_json::to_string(&item(Ok("recognized text".to_string()))).unwrap();
        assert!(json.contains("recognized text"));
        assert!(!json.contains("path"));
    }
}
