import AppKit
import DigUpKit
import PDFKit
import SwiftUI

/// The Ask window: a question about the indexed files, answered by the answer model from the hybrid search's best
/// passages (gemma-genie's Q&A layer). The answer streams in; its citations ([1], [2]) open the passage's file at its
/// page and pick the passage out in the list below. Without the answer model (2.1 GB, not part of onboarding's
/// download) the window offers to download it.
final class AskWindowController: NSObject, NSWindowDelegate {
    private unowned let app: AppController
    private var window: NSWindow?
    private let state: AskState

    init(app: AppController) {
        self.app = app
        state = AskState(app: app)
    }

    var isVisible: Bool { window?.isVisible == true }

    func show() {
        let window = self.window ?? makeWindow()
        app.present(window)
        app.engine.prewarm()   // the query encoder and the vectors, as the search panel does
    }

    func windowWillClose(_ notification: Notification) {
        state.stop()
        state.closePDF()
        app.windowClosed()
    }

    private func makeWindow() -> NSWindow {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 720, height: 600),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: false)
        window.title = "Ask"
        window.minSize = NSSize(width: 520, height: 400)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = NSHostingView(rootView: AskView(state: state, download: app.answerDownload))
        window.center()
        self.window = window
        return window
    }
}

@MainActor @Observable
final class AskState {
    enum Phase: Equatable {
        case idle
        case searching
        case answering
        case done
        case nothing          // no passage to answer from
        case failed(String)
    }

    struct Source: Identifiable {
        let source: AnswerSource
        let row: ResultRow
        var id: Int { source.number }
    }

    var question = ""
    private(set) var asked = ""
    private(set) var answer = ""
    private(set) var sources: [Source] = []
    private(set) var phase = Phase.idle
    var selected: Int?
    @ObservationIgnored private unowned let app: AppController
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var pdfWindow: NSWindow?
    @ObservationIgnored private var pdfJump = 0

    init(app: AppController) {
        self.app = app
    }

    var busy: Bool { phase == .searching || phase == .answering }
    var modelReady: Bool { app.answerer.modelReady }

    func ask() {
        let question = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty, !busy, modelReady else { return }
        generation += 1
        let current = generation
        asked = question
        answer = ""
        sources = []
        selected = nil
        phase = .searching
        let code = CodeQuery.text(of: question)
        let (engine, answerer) = (app.engine, app.answerer)
        Task {
            let found = await engine.answerSources(for: code ?? question, code: code != nil)
            guard current == generation else { return }
            sources = found.map { Source(source: $0.source, row: ResultRow($0.hit, terms: Answering.landmarks(in: $0.source.text) + Searcher.terms(code ?? question),
                                                                          query: code ?? question)) }
            guard !found.isEmpty else { return phase = .nothing }
            phase = .answering
            let messages = Answering.messages(question: code ?? question, sources: found.map(\.source))
            do {
                let done = try await answerer.answer(messages) { text in
                    Task { @MainActor [weak self] in
                        guard let self, current == generation else { return }
                        answer += text
                    }
                }
                log("ask: \(found.count) passages, \(done.promptTokens)+\(done.tokens) tokens in "
                    + String(format: "%.1f s", done.seconds) + (done.cancelled ? " (stopped)" : ""))
                await MainActor.run { if current == generation { phase = .done } }
            } catch {
                await MainActor.run { if current == generation { phase = .failed("\(error)") } }
            }
        }
    }

    /// Stops the answer being written, or the passages being found (Stop, or the window closing).
    func stop() {
        switch phase {
        case .searching:
            generation += 1
            phase = .idle
        case .answering:
            app.answerer.cancel()
        default:
            break
        }
    }

    /// A citation: its passage picked out in the list, its file opened at the passage's page.
    func open(_ number: Int) {
        guard let source = sources.first(where: { $0.source.number == number }) else { return }
        selected = number
        if !openPDF(source.row) { app.engine.open(source.row) }
    }

    /// A PDF citation in 捞起's own PDF viewer: Preview opens the file but doesn't go to the page, so an external
    /// open can't make the citation jump (a scanned page has no searchable text at all). The viewer also offers the
    /// ordinary external open as its own action.
    private func openPDF(_ row: ResultRow) -> Bool {
        guard let page = row.page, let document = PDFDocument(url: row.url), document.page(at: page - 1) != nil else {
            return false
        }
        let app = app
        pdfJump += 1
        let citation = PDFCitationView(row: row, document: document, jump: pdfJump) {
            app.engine.open(row)
        }
        if let hosting = pdfWindow?.contentView as? NSHostingView<PDFCitationView> {
            hosting.rootView = citation
        } else {
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 860, height: 680),
                                  styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                  backing: .buffered, defer: false)
            window.minSize = NSSize(width: 480, height: 360)
            window.isReleasedWhenClosed = false
            window.contentView = NSHostingView(rootView: citation)
            window.center()
            pdfWindow = window
        }
        pdfWindow?.title = "\(row.name) — p. \(page)"
        if let window = pdfWindow { app.present(window) }
        return true
    }

    func closePDF() {
        pdfWindow?.close()
        pdfWindow = nil
    }

    /// The answer with its citations as links (`digup-cite:N`).
    var attributedAnswer: AttributedString {
        var text = AttributedString()
        let clean = Answering.normalizingCitations(in: answer, count: sources.count)
        for part in Answering.parts(of: clean, count: sources.count) {
            switch part {
            case .text(let plain):
                text += AttributedString(plain)
            case .cite(let number):
                var cite = AttributedString("[\(number)]")
                cite.link = URL(string: "digup-cite:\(number)")
                cite.foregroundColor = .accentColor
                text += cite
            }
        }
        return text
    }
}

/// A citation's PDF at its page. PDFKit does the jump directly, including for a scanned page no text search can find;
/// the passage's own phrases are selected when the page has text.
struct PDFCitationView: View {
    let row: ResultRow
    let document: PDFDocument
    let jump: Int
    let openExternally: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(nsImage: NSWorkspace.shared.icon(forFile: row.url.path))
                    .resizable().frame(width: 18, height: 18)
                Text(row.title).lineLimit(1).truncationMode(.middle)
                Spacer()
                Button("Open in Default App", action: openExternally)
            }
            .padding(8)
            Divider()
            PDFCitationPage(url: row.url, document: document, page: row.page ?? 1, jump: jump,
                            words: row.foundWords + row.terms)
        }
    }
}

private struct PDFCitationPage: NSViewRepresentable {
    let url: URL
    let document: PDFDocument
    let page: Int
    let jump: Int
    let words: [String]

    final class Coordinator {
        var key = ""
    }

    private var key: String { "\(url.path)|\(page)|\(jump)" }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> PDFView {
        let view = PDFView()
        view.displayMode = .singlePageContinuous
        view.displaysPageBreaks = true
        view.autoScales = true
        view.document = document
        context.coordinator.key = key
        jump(in: view)
        return view
    }

    func updateNSView(_ view: PDFView, context: Context) {
        guard context.coordinator.key != key else { return }
        context.coordinator.key = key
        view.document = document
        jump(in: view)
    }

    private func jump(in view: PDFView) {
        guard let target = document.page(at: max(0, page - 1)) else { return }
        DispatchQueue.main.async {
            view.go(to: target)
            select(in: view, on: target)
        }
    }

    private func select(in view: PDFView, on page: PDFPage) {
        guard let text = page.string else { return }
        for word in words where word.count >= 3 {
            guard let range = SearchText.matches(of: word, in: text).first,
                  let selection = page.selection(for: NSRange(range, in: text)) else { continue }
            view.setCurrentSelection(selection, animate: false)
            view.scrollSelectionToVisible(nil)
            return
        }
    }
}

struct AskView: View {
    @Bindable var state: AskState
    let download: ModelDownload

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                TextField("Ask about your files, e.g. 押金是多少？", text: $state.question)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { state.ask() }
                    .disabled(!state.modelReady && !download.isReady)
                if state.busy {
                    Button("Stop") { state.stop() }
                } else {
                    Button("Ask") { state.ask() }
                        .keyboardShortcut(.defaultAction)
                        .disabled(state.question.trimmingCharacters(in: .whitespaces).isEmpty
                                  || !(state.modelReady || download.isReady))
                }
            }
            if !(state.modelReady || download.isReady) {
                downloadPanel
            } else {
                content
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var downloadPanel: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Answers need the answer model").font(.headline)
            Text("Qwen2.5-3B-Instruct writes answers from your files' passages, on this Mac: nothing leaves it. "
                 + "It's a one-time download of \(bytes(download.total)).")
                .foregroundStyle(.secondary)
            if download.isActive {
                ProgressView(value: download.fraction)
                Text(download.progressText).font(.caption).foregroundStyle(.secondary)
            } else {
                if case .failed(let message) = download.phase {
                    Text(message).font(.caption).foregroundStyle(.red)
                }
                Button("Download the Answer Model") { download.start() }
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
    }

    @ViewBuilder private var content: some View {
        switch state.phase {
        case .idle:
            ContentUnavailableView("Ask a question", systemImage: "text.bubble",
                                   description: Text("The answer comes from your indexed files, with numbered "
                                                     + "citations you can click."))
        case .nothing:
            ContentUnavailableView("Nothing in your files about that", systemImage: "magnifyingglass",
                                   description: Text("No indexed passage matches “\(state.asked)”."))
        case .failed(let message):
            Text(message).foregroundStyle(.red).textSelection(.enabled)
        case .searching, .answering, .done:
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        if state.answer.isEmpty, !state.busy {
                            Text("Stopped before the answer began.").foregroundStyle(.secondary)
                        } else if state.answer.isEmpty {
                            HStack(spacing: 8) {
                                ProgressView().controlSize(.small)
                                Text(state.phase == .searching ? "Finding passages…" : "Writing the answer…")
                                    .foregroundStyle(.secondary)
                            }
                        } else {
                            Text(state.attributedAnswer)
                                .font(.body)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .environment(\.openURL, OpenURLAction { url in
                                    guard url.scheme == "digup-cite", let number = Int(url.absoluteString
                                        .dropFirst("digup-cite:".count)) else { return .systemAction }
                                    state.open(number)
                                    withAnimation { proxy.scrollTo(number, anchor: .center) }
                                    return .handled
                                })
                        }
                        if !state.sources.isEmpty {
                            Divider()
                            Text("Sources").font(.headline)
                            ForEach(state.sources) { source in
                                AskSourceRow(source: source, selected: state.selected == source.id) {
                                    state.open(source.id)
                                }
                                .id(source.id)
                            }
                        }
                    }
                    .padding(.vertical, 4)
                }
            }
        }
    }
}

struct AskSourceRow: View {
    let source: AskState.Source
    let selected: Bool
    let open: () -> Void

    var body: some View {
        Button(action: open) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text("[\(source.id)]").font(.body.monospacedDigit()).foregroundStyle(Color.accentColor)
                    Image(nsImage: NSWorkspace.shared.icon(forFile: source.row.url.path))
                        .resizable().frame(width: 16, height: 16)
                    Text(source.source.title).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Text(source.row.folder).font(.caption).foregroundStyle(.tertiary)
                        .lineLimit(1).truncationMode(.head)
                }
                Text(source.source.text)
                    .font(.callout).foregroundStyle(.secondary)
                    .lineLimit(selected ? nil : 2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(8)
            .background(selected ? Color.accentColor.opacity(0.12) : .clear, in: RoundedRectangle(cornerRadius: 6))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}
