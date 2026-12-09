use simd_paddle_ocr_rs::{
    ExecutionTarget, ModelPreset, OcrModelSet, OcrPlan, OcrRequest, RunOptions,
    image::{ImageView, PixelFormat},
};
use std::{
    error::Error,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
};

const USAGE: &str = "Usage: digup-ocr --models-dir PATH [--threads N] IMAGE\n\
       digup-ocr --daemon --models-dir PATH [--threads N] [--workers N] [--execution cpu|auto|gpu] [--recognition-batch N] [--model-preset tiny|small]\n\
Reads JPEG or PNG images and writes recognized text. In daemon mode, requests are UTF-8\n\
JSON lines ({\"id\":1,\"paths\":[...]}) on stdin and answers are JSON lines on stdout.\n\
Model files are local; nothing is downloaded or sent anywhere.";

struct Args {
    image: Option<PathBuf>,
    models: PathBuf,
    threads: Option<usize>,
    workers: usize,
    recognition_batch: usize,
    preset: ModelPreset,
    execution: ExecutionTarget,
    daemon: bool,
}

fn parse_args() -> Result<Option<Args>, Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut models = None::<PathBuf>;
    let mut threads = None;
    let mut workers = None::<usize>;
    let mut recognition_batch = None::<usize>;
    let mut preset = None::<ModelPreset>;
    let mut execution = None::<ExecutionTarget>;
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
            Some("--execution") => {
                let value = args.next().ok_or("--execution requires a value")?;
                let text = value
                    .to_str()
                    .ok_or("--execution must be cpu, auto, or gpu")?;
                execution = Some(match text {
                    "cpu" => ExecutionTarget::Cpu,
                    "auto" => ExecutionTarget::Auto,
                    "gpu" => ExecutionTarget::Gpu,
                    _ => return Err("--execution must be cpu, auto, or gpu".into()),
                });
            }
            Some("--recognition-batch") => {
                let value = args.next().ok_or("--recognition-batch requires a value")?;
                recognition_batch = Some(parse_count(&value, "--recognition-batch")?);
            }
            Some("--model-preset") => {
                let value = args.next().ok_or("--model-preset requires a value")?;
                let text = value
                    .to_str()
                    .ok_or("--model-preset must be tiny or small")?;
                preset = Some(match text {
                    "tiny" => ModelPreset::ChineseV6Tiny,
                    "small" => ModelPreset::ChineseV6Small,
                    _ => return Err("--model-preset must be tiny or small".into()),
                });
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
        recognition_batch: recognition_batch.unwrap_or_else(|| {
            std::env::var("DIGUP_OCR_RECOGNITION_BATCH")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(1)
        }),
        preset: preset.unwrap_or_else(|| match std::env::var("DIGUP_OCR_PRESET").as_deref() {
            Ok("tiny") => ModelPreset::ChineseV6Tiny,
            _ => ModelPreset::ChineseV6Small,
        }),
        execution: execution.unwrap_or_else(|| {
            match std::env::var("DIGUP_OCR_EXECUTION").as_deref() {
                Ok("gpu") => ExecutionTarget::Gpu,
                Ok("auto") => ExecutionTarget::Auto,
                _ => ExecutionTarget::Cpu,
            }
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

fn plan(
    models: PathBuf,
    preset: ModelPreset,
    threads: Option<usize>,
    execution: ExecutionTarget,
    recognition_batch: usize,
) -> Result<OcrPlan, Box<dyn Error>> {
    let models = OcrModelSet::from_directory(models, preset, false)?;
    let mut builder = models
        .builder()
        .direction_classification(false)
        .execution_target(execution)
        .recognition_batch_size(recognition_batch);
    if let Some(threads) = threads {
        builder = builder.cpu_context(std::sync::Arc::new(
            simd_paddle_ocr_rs::cpu::CpuContext::new(threads)?,
        ));
    }
    Ok(builder.build()?)
}

fn decode(path: &Path) -> Result<image::RgbImage, Box<dyn Error>> {
    Ok(image::ImageReader::open(path)
        .map_err(|error| format!("open {}: {error}", path.display()))?
        .with_guessed_format()?
        .decode()
        .map_err(|error| format!("decode {}: {error}", path.display()))?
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
    path: String,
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
            .map(|path| item(path, pool.recognize(Path::new(path))))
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
                    let _ = send.send((index, item(&path, result)));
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

fn item(path: &str, result: Result<String, String>) -> BatchItem {
    match result {
        Ok(text) => BatchItem {
            path: path.to_string(),
            text: Some(text),
            error: None,
        },
        Err(error) => BatchItem {
            path: path.to_string(),
            text: None,
            error: Some(error),
        },
    }
}

fn serve(plan: OcrPlan, workers: usize) -> Result<(), Box<dyn Error>> {
    let pool = Arc::new(RequestPool::new(plan));
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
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
    let plan = plan(
        args.models,
        args.preset,
        args.threads,
        args.execution,
        args.recognition_batch,
    )?;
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
