use simd_paddle_ocr_rs::{
    ModelPreset, OcrModelSet, RunOptions,
    image::{ImageView, PixelFormat},
};
use std::{error::Error, path::PathBuf};

const USAGE: &str = "Usage: digup-ocr --models-dir PATH [--threads N] IMAGE\n\
Reads a JPEG or PNG and writes recognized text lines to stdout. Model files are local;\n\
nothing is downloaded or sent anywhere.";

struct Args {
    image: PathBuf,
    models: PathBuf,
    threads: Option<usize>,
}

fn parse_args() -> Result<Option<Args>, Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut models = None::<PathBuf>;
    let mut threads = None;
    let mut image = None::<PathBuf>;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--models-dir") => {
                let value = args.next().ok_or("--models-dir requires a value")?;
                models = Some(value.into());
            }
            Some("--threads") => {
                let value = args.next().ok_or("--threads requires a value")?;
                let text = value
                    .to_str()
                    .ok_or("--threads must be a positive integer")?;
                let count: usize = text.parse()?;
                if !(1..=1024).contains(&count) {
                    return Err("--threads must be within 1..=1024".into());
                }
                threads = Some(count);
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
    Ok(Some(Args {
        image: image.ok_or("an image path is required")?,
        models: models.ok_or("--models-dir is required")?,
        threads,
    }))
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(args) = parse_args()? else {
        println!("{USAGE}");
        return Ok(());
    };
    let pixels = image::ImageReader::open(&args.image)
        .map_err(|error| format!("open {}: {error}", args.image.display()))?
        .with_guessed_format()?
        .decode()
        .map_err(|error| format!("decode {}: {error}", args.image.display()))?
        .to_rgb8();
    let input = ImageView::new(
        pixels.as_raw(),
        pixels.width() as usize,
        pixels.height() as usize,
        0,
        PixelFormat::Rgb24,
    )?;
    let models = OcrModelSet::from_directory(args.models, ModelPreset::ChineseV6Small, false)?;
    let mut builder = models.builder().direction_classification(false);
    if let Some(threads) = args.threads {
        builder = builder.cpu_context(std::sync::Arc::new(
            simd_paddle_ocr_rs::cpu::CpuContext::new(threads)?,
        ));
    }
    let mut request = builder.build()?.request()?;
    let result = request.run(input, RunOptions::default())?;
    println!("{}", result.text);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("digup-ocr: {error}");
        std::process::exit(1);
    }
}
