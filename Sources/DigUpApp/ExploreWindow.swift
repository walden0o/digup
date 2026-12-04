import AppKit
import DigUpKit
import SwiftUI

/// The Explore window: the index's files grouped by meaning (dowse's cluster browse), no query needed. Each cluster
/// is a section of file rows; click opens the file. Recomputed on open — the landscape moves as indexing does.
final class ExploreWindowController: NSObject, NSWindowDelegate {
    private unowned let app: AppController
    private var window: NSWindow?
    private let state = ExploreState()

    init(app: AppController) {
        self.app = app
    }

    var isVisible: Bool { window?.isVisible == true }

    func show() {
        let window = self.window ?? makeWindow()
        app.present(window)
        state.load(engine: app.engine)
    }

    func close() {
        window?.close()
    }

    private func makeWindow() -> NSWindow {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 720, height: 560),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: false)
        window.title = "Explore"
        window.minSize = NSSize(width: 520, height: 380)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = NSHostingView(rootView: ExploreView(state: state))
        window.center()
        self.window = window
        return window
    }
}

@Observable
final class ExploreState {
    var clusters: [FileCluster] = []
    var loading = true

    func load(engine: Engine) {
        loading = true
        Task {
            let clusters = await engine.explore()
            await MainActor.run {
                self.clusters = clusters
                self.loading = false
            }
        }
    }
}

struct ExploreView: View {
    let state: ExploreState

    var body: some View {
        if state.loading {
            ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if state.clusters.isEmpty {
            ContentUnavailableView("Not enough files yet",
                                   systemImage: "square.grid.2x2",
                                   description: Text("Explore groups files by meaning once a few are indexed."))
        } else {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 20) {
                    ForEach(Array(state.clusters.enumerated()), id: \.offset) { _, cluster in
                        Section {
                            ForEach(cluster.files, id: \.self) { path in
                                ExploreRow(path: path, isCenter: path == cluster.center)
                            }
                        } header: {
                            Text(URL(fileURLWithPath: cluster.center).deletingPathExtension().lastPathComponent)
                                .font(.headline)
                                .padding(.bottom, 2)
                        }
                    }
                }
                .padding(20)
            }
        }
    }
}

struct ExploreRow: View {
    let path: String
    let isCenter: Bool

    var body: some View {
        Button {
            NSWorkspace.shared.open(URL(fileURLWithPath: path))
        } label: {
            HStack(spacing: 8) {
                Image(nsImage: NSWorkspace.shared.icon(forFile: path))
                    .resizable().frame(width: 20, height: 20)
                Text(URL(fileURLWithPath: path).lastPathComponent)
                    .lineLimit(1).truncationMode(.middle)
                if isCenter {
                    Image(systemName: "star.fill").foregroundStyle(.secondary).font(.caption2)
                }
                Spacer()
                Text(path.deletingLastPathComponent)
                    .font(.caption).foregroundStyle(.tertiary)
                    .lineLimit(1).truncationMode(.head)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

private extension String {
    var deletingLastPathComponent: String { (self as NSString).deletingLastPathComponent }
}
