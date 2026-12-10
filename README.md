# 捞起（开发代号：digup）

端侧全模态文件搜索：用自然语言找到自己电脑里的照片、截图、PDF、文档、表格、幻灯片、音频、视频和代码。索引、向量化和问答都在本地运行，不把文件上传到云端。

本仓库是 [ARahim3/DigUp](https://github.com/ARahim3/DigUp) 的 fork，在原有跨平台搜索基座上继续做了中文检索、可解释结果、相似文件、本地 RAG 问答、OCR/索引性能和媒体向量算力治理等改造。产品中文名已确定为“捞起”；英文名、包名和 CLI 技术标识仍在过渡方案中，因此代码、包和部分文档暂时仍会看到 DigUp/digup。

## 这个 fork 已完成的改造

| 方向 | 已完成的工作 |
|---|---|
| 中文与国内网络 | 支持通过 `DIGUP_HF_ENDPOINT` 或 `hfEndpoint` 使用 Hugging Face 镜像（如 `https://hf-mirror.com`）；修复中日韩语义索引相关问题；改进中文连写查询的关键词召回，整句没有索引命中时按相邻字对回退；修复长中文页和只命中文件名时的问答取段问题。 |
| 搜索结果可解释 | 关键词命中高亮、句级命中预览、小索引下的语义分数 z-gate，减少“为什么给我这个结果”的不确定感。 |
| 相似文件与音乐标签 | `digup similar` / macOS 结果右键 Find Similar；音乐文件的 artist/title/album/genre 标签索引。 |
| 文档覆盖 | 老格式 `.doc/.xls/.ppt` 和损坏/异形 Office 文件可通过本机安装的 LibreOffice 兜底转换；Windows/Linux 使用 PDFium、miniz、stb 等便携解析层。未知类型、压缩包、安装包只做文件名索引，不读取内容、不做语义向量。 |
| 本地问答 | `digup ask` CLI 和 macOS Ask 窗口：先从索引检索段落，再由本机 Qwen2.5-3B-Instruct 生成带编号引用的回答；macOS 引用可打开内置 PDF 查看器并跳到对应页、高亮相关文字。 |
| 性能与算力治理 | 第二阶段图片/扫描页向量与 extraction 重叠，扫描页渲染结果复用；混合 OCR 检测模型显著降低截图/扫描页成本。可按目录暂停新增图片/音频/视频语义向量，保留文件名、正文和 OCR 文本搜索，GUI 可查看热点、预览影响并恢复。 |
| 模型分发 | 搜索模型和答案模型都固定版本、固定字节数和 SHA-256；下载支持断点续传。答案模型只在使用 Ask 时按需下载。 |
| 工程质量 | macOS / Linux / Windows shell CI；`swift test`、Rust shell 测试和 eval 数据集。 |

## 当前能力

| 能力 | macOS | Windows | Linux |
|---|---:|---:|---:|
| 语义搜索：照片、截图、PDF、文档、音频、视频 | ✅ | ✅ | ✅ |
| 文件名和正文关键词搜索（含未知类型/压缩包/安装包的文件名） | ✅ | ✅ | ✅ |
| 中文连写查询关键词召回改进 | ✅ | ✅ | ✅ |
| 代码搜索 | ✅ | ✅ | ✅ |
| 音乐标签索引 | ✅ | ✅ | ✅ |
| LibreOffice 文档兜底 | ✅ 老 `.xls/.ppt` 也需 LibreOffice | ✅ 需安装 LibreOffice | ✅ 需安装 LibreOffice |
| 截图/扫描 PDF 内文字 OCR | ✅ RapidOCR/PP-OCRv6 本地模型 | ✅ RapidOCR/PP-OCRv6 本地模型 | ✅ RapidOCR/PP-OCRv6 本地模型 |
| 按目录暂停/恢复新增媒体语义向量 | ✅ | ✅ | ✅ |
| RAW 照片、SVG | ✅ | ⚠️ SVG 经 ffmpeg/librsvg；RAW 需可选 ImageMagick/libraw | ⚠️ SVG 经 ffmpeg/librsvg；RAW 需可选 ImageMagick/libraw |
| CLI：search / similar / ask | ✅ | ✅ | ✅ |
| Find Similar 图形界面 | ✅ | ✅（结果右键） | ✅（结果右键） |
| Ask 图形界面、答案模型下载面板 | ✅ | ✅ | ✅ |
| PDF 引用内置跳页/高亮查看器 | ✅ | ❌ | ❌ |

跨平台功能一致是**保留下来的核心功能**的硬要求，但不等于把现有所有功能无差别移植到三端。结合产品审阅，索引、搜索、预览/高亮、结果打开、代码搜索和带引用的单轮 Ask 是核心；Explore 聚类视图已从产品中移除；Find Similar 保留为结果右键里的轻量动作；Ask 不多轮扩张，只做可信引用层。桌面端剩余主要差距是 RAW / SVG 的条件支持和 Windows/Linux PDF 引用跳页。

## OCR、可选格式支持

三端使用同一套本地 OCR：Rust 编写的 `digup-ocr` helper 通过 simd-paddle-ocr-rs 运行 PP-OCRv6 混合模型（Tiny detector + Small recognizer）。helper 和模型随应用一起分发，全部在本机运行；不会把截图或扫描 PDF 上传到网络。模型固定版本、固定 SHA-256，源码构建时由 `scripts/fetch-ocr-models.sh` 下载到 `Vendor/ocr-models`。

Windows/Linux 的便携引擎尽量保持离线、可降级：

- **SVG**：由 ffmpeg 的 `librsvg` 解码器栅格化；使用无 librsvg 的 ffmpeg 时会在文件状态中说明。
- **RAW**：通过可选 ImageMagick（`magick`，Linux/macOS 也兼容 `convert`）及其 libraw/DNG delegate 解码 CR2/CR3/NEF/ARW/DNG/RAF/ORF/RW2。未安装时会明确标记需要 ImageMagick，不会静默跳过。

这些外部工具只在索引本机文件时运行；不会把文件内容上传到网络。OCR 不依赖这些外部工具。

## 模型、隐私和网络

- 搜索模型：EmbeddingGemma 2 Q8_0 GGUF，总计约 865 MB。
- 问答模型：Qwen2.5-3B-Instruct Q4_K_M GGUF，约 2.1 GB；只在使用 `ask` 或 Ask 窗口时按需下载。
- 模型文件来自 Hugging Face 上固定 repository 和 revision，下载后校验字节数与 SHA-256。
- 默认 endpoint 是 `https://huggingface.co`；可用环境变量切换到镜像：

```bash
export DIGUP_HF_ENDPOINT=https://hf-mirror.com
```

- 文件内容、索引、搜索和问答都在本机完成。软件只会为下载模型和检查更新访问网络；不上传用户文件、搜索词或索引。

## 安装状态

这个 fork 目前还没有正式发布安装包，也没有继承上游发布产物作为本项目的 release。当前推荐使用源码构建。正式发布前还需要完成更名、跨端一致化和真实整机验收。

## 从源码构建

### macOS 应用

要求：macOS 14+，Xcode / Swift 6.2+，Rust/rustup（构建 `digup-ocr`；首次会自动使用 `ocr-helper/rust-toolchain.toml` 指定的 nightly）。

```bash
git clone https://github.com/walden0o/digup.git
cd digup
./build.sh
```

构建产物是 `build.noindex/DigUp.app`。默认按当前 Mac 架构构建；在 Apple silicon 机器上为 Intel Mac 交叉构建并生成未签名开发 DMG：

```bash
MACOS_ARCH=x86_64 scripts/package-macos-dev-dmg.sh
```

该脚本输出 `build.noindex/dev-dmg/捞起-<版本>-macos-x86_64-dev.dmg`，DMG 内的应用副本名为 `捞起.app`。它只用于开发/测试：没有 Developer ID 签名和公证，Gatekeeper 会提示需要确认。正式签名、公证 DMG 仍使用 `scripts/release.sh`，需要 Apple 凭证。

开发运行可以使用隔离的测试索引、模型目录和 settings：

```bash
scripts/dev-run.sh
```

常用测试变量：

```bash
ROOTS=/path/to/test-corpus INDEX=/path/to/index MODELS=/path/to/models scripts/dev-run.sh
```

不要把临时测试语料或索引放在 `/tmp` 后再依赖它们；系统可能清理临时目录。

### Linux / Windows 引擎和 CLI

引擎本体是 Swift。Linux 和 Windows 还需要先准备 portable 依赖：

```bash
scripts/fetch-vendor.sh   # SQLite FTS5、stb、miniz、PDFium，按 SHA-256 固定版本校验
scripts/build-ffmpeg.sh   # 便携媒体解码
scripts/build-llama.sh    # llama.cpp 运行时
swift build -c release
swift test
```

Windows/Linux 图形 shell 在 `shell/`，使用 Tauri/Rust；shell 测试：

```bash
cd shell/src-tauri
cargo test
```

完整 Windows/Linux 打包过程见 `.github/workflows/packages.yml`、`scripts/package-windows.sh` 和 `scripts/package-linux.sh`。

## CLI 速查

```bash
# 下载搜索模型；答案模型用 --answer
digup download-model --to /path/to/models
digup download-model --to /path/to/models --answer

# 建索引并搜索
DIGUP_MODELS=/path/to/models digup index ~/Documents --index /path/to/index
DIGUP_MODELS=/path/to/models digup search "青岚站备用电池的校准电压" --index /path/to/index

# 找相似
DIGUP_MODELS=/path/to/models digup similar ~/Documents/report.pdf --index /path/to/index

# 查看媒体向量热点；暂停/恢复某个目录的新增图片/音频/视频语义向量
digup media status --index /path/to/index
digup media impact ~/Pictures/generated --index /path/to/index
digup media pause ~/Pictures/generated --index /path/to/index
digup media resume ~/Pictures/generated --index /path/to/index

# 本地问答；回答末的 [1] [2] 是引用编号
DIGUP_MODELS=/path/to/models digup ask "青岚站备用电池的校准电压是多少？" --index /path/to/index

# 代码搜索/问答用 code: 前缀
digup search "code: retry a request with backoff" --index /path/to/index
digup ask "code: 这个项目的重试逻辑在哪里？" --index /path/to/index
```

完整参数：

```bash
digup --help
```

## 测试与 evals

```bash
swift test
cd shell/src-tauri && cargo test
node --test shell/tests/*.test.cjs
```

搜索质量 eval：

```bash
digup eval evals/synthetic.json --index /path/to/test-index
digup eval evals/multilingual.json --index /path/to/test-index
digup eval evals/code.json --index /path/to/test-index
digup eval evals/chinese.json --index /path/to/test-index
```

`evals/chinese.json` 使用仓库内的小中文 fixture（`evals/chinese-corpus`），覆盖中文事实问答、中英/数字混排、繁简转换和近义干扰项；`$EVAL` 会展开为 eval 文件所在目录。当前 eval 集能够防止回归，但还不能替代真实用户整机验收。长 PDF、扫描件/OCR 和真实中文语料仍是后续重点。

## 架构

- `Sources/DigUpKit`：跨平台搜索引擎、索引、抽取器、排序、问答检索。
- `Sources/DigUpKit/Platform/Apple`：macOS/iOS 平台能力，如 PDFKit、Metal、Spotlight 元数据。
- `Sources/DigUpKit/Platform/Portable`：Windows/Linux 便携实现，如 PDFium、miniz、stb、ffmpeg/ffprobe 调用。
- `Sources/DigUpApp`：macOS SwiftUI/AppKit 应用。
- `Sources/digup`：三端 CLI，同时也是 GUI 的 index/search/model helper。
- `shell/`：Windows/Linux Tauri 图形 shell。
- `ocr-helper/`：三端共用的本地 RapidOCR/PP-OCRv6 OCR helper。
- `evals/`、`scripts/testbed/`：搜索质量回归数据和测试语料生成。

## 致谢与参考

本项目直接基于并感谢：

- [ARahim3/DigUp](https://github.com/ARahim3/DigUp)：原始跨平台端侧语义搜索项目，本仓库从其 fork。
- [windmaple/GemmaFind](https://github.com/windmaple/GemmaFind)：句级命中解释、模态校准混合排序和键盘优先交互的参考。
- [WalidHadri-Iron/dowse](https://github.com/WalidHadri-Iron/dowse)：Find Similar、Explore 聚类浏览和音乐标签索引的参考。
- [sbmandava/gemma-genie](https://github.com/sbmandava/gemma-genie)：本地文件问答和文档解析兜底思路的参考。

关键模型和开源组件：

- Google DeepMind [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) / [ggml-org GGUF conversion](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF)
- [Qwen2.5-3B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [SQLite](https://www.sqlite.org/) FTS5
- [PDFium](https://pdfium.googlesource.com/pdfium/) / [pdfium-binaries](https://github.com/bblanchon/pdfium-binaries)
- [ffmpeg](https://ffmpeg.org/) 与 [dav1d](https://code.videolan.org/videolan/dav1d)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) / [RapidOCR](https://github.com/RapidAI/RapidOCR) PP-OCRv6 Tiny detector + Small recognizer 与 [simd-paddle-ocr-rs](https://github.com/mg-chao/simd-paddle-ocr-rs)
- [OpenCC](https://github.com/BYVoid/OpenCC) `TSCharacters.txt`：内嵌单字繁简映射，保证三端中文归一行为一致
- [jieba](https://github.com/fxsjy/jieba) `dict.txt`：内嵌压缩中文词频表，用于三端一致的查询分词
- [Tauri](https://tauri.app/)
- [LibreOffice](https://www.libreoffice.org/)
- [Sparkle](https://github.com/sparkle-project/Sparkle)
- [stb](https://github.com/nothings/stb)、[miniz](https://github.com/richgel999/miniz)

各组件许可证见 `Resources/Acknowledgements.txt`、`scripts/notices.py` 和对应上游项目。

## License

MIT。原始项目版权见 `LICENSE`；fork 的后续改动同样按 MIT 发布。

---

## English summary

捞起 (working technical codename: digup) is a local-first, cross-platform multimodal file search fork of [ARahim3/DigUp](https://github.com/ARahim3/DigUp). It searches photos, screenshots, PDFs, documents, spreadsheets, slides, audio, video and code by meaning, with local EmbeddingGemma 2 inference, keyword fallback, citations for local question answering, and no upload of user files. Installers, archives and unknown file types are indexed by name only, never read for content or embedded.

This fork adds Chinese-oriented retrieval fixes, Hugging Face mirror support, sentence/hit highlighting, Find Similar, music-tag indexing, LibreOffice fallback parsing, and a local RAG layer using Qwen2.5-3B-Instruct. The CLI already exposes search/similar/ask across platforms. The product direction is now to subtract unproven experimental surface first, then make the retained core consistent across macOS, Windows and Linux; the experimental Explore cluster view has been removed, while Ask remains a citation-first answer layer rather than a multi-turn assistant.

There is no formal release of this fork yet. Build from source with `./build.sh` on macOS, or use `scripts/fetch-vendor.sh`, `scripts/build-ffmpeg.sh`, `scripts/build-llama.sh` and `swift build -c release` for the portable engine/CLI. See the Chinese sections above for detailed capabilities, caveats, development commands and acknowledgements.
