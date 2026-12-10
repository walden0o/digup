import Foundation

/// What a file is, for indexing and for grouping results.
public enum FileKind: String, CaseIterable, Sendable, Codable {
    case screenshot, image, pdf, doc, audio, video
    /// Any other regular file. Only its name and folder are indexed; its bytes are never read or embedded.
    case file
    /// Source code, a repo's docs and notebooks: only in the code index (`IndexOptions.code`).
    case code

    /// The order of the first indexing pass: what people look for most comes first.
    static let indexingOrderSQL = """
        CASE kind WHEN 'screenshot' THEN 0 WHEN 'image' THEN 1 WHEN 'pdf' THEN 2 WHEN 'doc' THEN 3
        WHEN 'audio' THEN 4 WHEN 'video' THEN 5 ELSE 6 END
        """
}

/// One searchable piece of a file.
public enum SegmentKind: String, Sendable {
    case name             // file name + folder names (keyword search only)
    case image            // the image itself
    case ocr              // text RapidOCR read from a screenshot
    case page             // a PDF page's text
    case pageImage = "page_image"  // a PDF page rendered as an image (scans, slides)
    case chunk            // a piece of a document's text
    case audio            // a window of audio (a file or a video's soundtrack)
    case frame            // a video keyframe
    case lines            // a stretch of a code file: loc to loc_end are its first and last lines
    case cells            // a stretch of a notebook: loc to loc_end are its first and last cells, from 1
}

/// What produced a segment's vector. Scores are normalized per modality because text vectors score higher than
/// image or audio vectors for the same topic (measured: 0.75–0.86 vs 0.67–0.78). OCR text is its own pool: it is
/// embedded as text, but calibrated away from documents so screenshots don't inherit the document-text scale.
public enum Modality: String, Sendable, CaseIterable {
    case none, text, image, audio, ocr
}

/// A multimedia semantic-vector input a folder policy can pause independently of keyword/OCR indexing.
public enum MediaVectorKind: String, CaseIterable, Sendable {
    case image, audio, video
}

/// One persisted folder rule. `path` is canonicalized the same way the crawler reports paths; `modalities` is the
/// set of new media semantic vectors paused under it. Existing vectors stay searchable.
public struct MediaVectorPolicy: Equatable, Sendable {
    public let path: String
    public let modalities: Set<MediaVectorKind>
    public let enabled: Bool
    public let updatedAt: Double

    public init(path: String, modalities: Set<MediaVectorKind>, enabled: Bool, updatedAt: Double) {
        self.path = path
        self.modalities = modalities
        self.enabled = enabled
        self.updatedAt = updatedAt
    }
}

/// An immutable in-memory view of the enabled rules, safe to share with extraction preparation threads.
public struct MediaVectorPolicySnapshot: Sendable {
    public let rules: [MediaVectorPolicy]

    public init(rules: [MediaVectorPolicy] = []) {
        self.rules = rules.filter(\.enabled)
    }

    public func pauses(_ kind: MediaVectorKind, at path: String) -> Bool {
        rules.contains { rule in
            rule.modalities.contains(kind) && FolderSelection.isInside(path, rule.path)
        }
    }
}

/// Deferred media semantic-vector work split into active work and policy-paused, recoverable work.
public struct MediaVectorQueueCounts: Sendable {
    public let active: Int
    public let paused: Int
    public let activeImages: Int
    public let pausedImages: Int
    public let activeMedia: Int
    public let pausedMedia: Int
    public let activeAudio: Int
    public let pausedAudio: Int
    public let activeVideo: Int
    public let pausedVideo: Int

    public init(active: Int, paused: Int, activeImages: Int, pausedImages: Int, activeMedia: Int, pausedMedia: Int,
                activeAudio: Int = 0, pausedAudio: Int = 0, activeVideo: Int = 0, pausedVideo: Int = 0) {
        self.active = active
        self.paused = paused
        self.activeImages = activeImages
        self.pausedImages = pausedImages
        self.activeMedia = activeMedia
        self.pausedMedia = pausedMedia
        self.activeAudio = activeAudio
        self.pausedAudio = pausedAudio
        self.activeVideo = activeVideo
        self.pausedVideo = pausedVideo
    }
}

/// One folder where deferred media semantic-vector work is concentrated.
public struct MediaVectorWorkHotspot: Sendable {
    public let path: String
    public let active: Int
    public let paused: Int
    public let activeImages: Int
    public let pausedImages: Int
    public let activeMedia: Int
    public let pausedMedia: Int
    public let activeAudio: Int
    public let pausedAudio: Int
    public let activeVideo: Int
    public let pausedVideo: Int
    /// The nearest hotspot in the same result whose folder contains this one, for transparent nested display.
    public let parent: String?
    public let depth: Int

    public init(path: String, active: Int, paused: Int, activeImages: Int, pausedImages: Int,
                activeMedia: Int, pausedMedia: Int, activeAudio: Int = 0, pausedAudio: Int = 0,
                activeVideo: Int = 0, pausedVideo: Int = 0, parent: String? = nil, depth: Int = 0) {
        self.path = path
        self.active = active
        self.paused = paused
        self.activeImages = activeImages
        self.pausedImages = pausedImages
        self.activeMedia = activeMedia
        self.pausedMedia = pausedMedia
        self.activeAudio = activeAudio
        self.pausedAudio = pausedAudio
        self.activeVideo = activeVideo
        self.pausedVideo = pausedVideo
        self.parent = parent
        self.depth = depth
    }

    public var total: Int { active + paused }
}

/// Indexing settings. Anything that changes vectors is part of `fingerprint`; an index never mixes settings.
public struct IndexOptions: Sendable {
    /// This index is the code index: the code folders' source files, their repos' docs and their notebooks, read as
    /// stretches of whole lines (`CodeExtractor`), and nothing else (`Rules.classifyCode`).
    public var code = false
    /// Characters a stretch of code holds at most (whole lines; a longer line is a stretch of its own). On the real-code
    /// eval (2026-10-09) 1,200 and 3,600 both lost to it: shorter cut functions apart, longer blurred them together.
    public var codeStretch = 1800
    /// A bigger source file was made by a program (an amalgamation, data written as code): left out. Hand-written
    /// files can pass 256 KB (llama.cpp's CPU ops are 426 KB), rarely 1 MB.
    public var maxCodeBytes = 1 << 20
    /// A notebook's file holds its outputs too (pictures, tables): bigger than this, it isn't read.
    public var maxNotebookBytes = 20 << 20
    public var includeCode = false
    /// Loose source files outside code projects count as documents in the main index (settings can turn this off).
    /// `includeCode` is broader: it adds data files too.
    public var includeLooseCode = true
    public var includeDatasets = false
    public var minImageSide = 256
    /// Long files are read a step at a time: the first step in the first pass (every file gets searchable sooner), the
    /// rest after everything else (`Indexer.finishLongFiles`). PDFs up to `bigPDFPages` are read whole at once.
    public var bigPDFPages = 50
    public var pdfStep = 30                // pages
    public var docStep = 40                // chunks of one document in the first pass
    /// Only machine-made giants get this far: a file's pages or chunks past these are left out.
    public var maxPages = 5_000
    public var maxChunks = 5_000           // chunks past this are left out
    public var minPageText = 200           // fewer characters than this: embed the rendered page instead
    public var photoBudget = 140           // vision soft tokens: 70 / 140 / 280 / 560 / 1120
    public var screenshotBudget = 280
    public var pageBudget = 280
    public var frameBudget = 70
    public var frameInterval = 3.0         // seconds between sampled video frames (near-duplicates are dropped)
    public var audioWindow = 30.0          // the model silently ignores audio past 30 s of one input
    public var audioHop = 25.0
    /// Temporary WAV/JPEG bytes one media file may decode to before indexing stops with a clear error. High enough
    /// for ordinary films and podcasts; it bounds pathological or very long files rather than changing normal results.
    public var mediaScratchBytes = ScratchQuota.defaultMediaLimitBytes
    /// Temporary PNG/JPEG bytes one extraction batch may write, mostly scanned PDF pages. The normal worst case is far
    /// below this because pages render at most 1400 px long-side and a whole short PDF is at most 50 pages.
    public var imageScratchBytes = ScratchQuota.defaultImageBatchLimitBytes
    public var excludedFolders: [String] = []
    public var excludedExtensions: Set<String> = []

    public init() {}

    /// File extensions as people write them ("HEIC, .txt *.md") → ["heic", "txt", "md"].
    public static func extensions(_ text: String) -> Set<String> {
        Set(text.split(whereSeparator: { $0 == "," || $0.isWhitespace }).map { word in
            word.drop { $0 == "*" || $0 == "." }.lowercased()
        }.filter { !$0.isEmpty })
    }

    var fingerprint: String {
        // "code1": how code is read (stretches of lines, the path in its repo as the title). A change to it is a new
        // number, and every code index is read again.
        if code { return "code1 lines\(codeStretch)" }
        return "photo\(photoBudget) shot\(screenshotBudget) page\(pageBudget) frame\(frameBudget)/\(frameInterval)s audio\(audioWindow)/\(audioHop)s"
    }
}

/// EmbeddingGemma 2's task prompts (model card). Media inputs take no prompt.
public enum Prompts {
    public static func query(_ text: String) -> String { "task: search result | query: \(text)" }

    /// A search of the code index (`CodeQuery`): the model card's prompt for finding code by what it does. Code is
    /// embedded as any document is (`document`, its path in its repo as the title). Measured against the search prompt
    /// on the real-code eval (2026-10-09, 27 queries): 24 vs 22 in the top 5, MRR 0.79 vs 0.75.
    public static func codeQuery(_ text: String) -> String { "task: code retrieval | query: \(text)" }

    public static func document(title: String?, text: String) -> String {
        "title: \((title?.isEmpty ?? true) ? "none" : title!) | text: \(text)"
    }
}

/// "code: retry with backoff": a search of the code index, and nothing else. Without the prefix a search never sees
/// code (the code index is a file of its own: `IndexStore.codeFile`).
public enum CodeQuery {
    public static let prefix = "code:"

    /// What's typed after "code:" ("" for "code:" alone), or nil for a search that isn't one of code.
    public static func text(of query: String) -> String? {
        let trimmed = query.drop { $0.isWhitespace }
        guard trimmed.count >= prefix.count, trimmed.prefix(prefix.count).lowercased() == prefix else { return nil }
        return trimmed.dropFirst(prefix.count).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
