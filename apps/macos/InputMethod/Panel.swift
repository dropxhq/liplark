import AppKit

// Never take focus from the IMK client or put unconfirmed text into its document.
final class CandidatePanel {
    private let panel = NSPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless],
                                backing: .buffered, defer: false)
    private let label = NSTextField(wrappingLabelWithString: "")
    private var dismissal: Timer?

    init() {
        panel.level = .popUpMenu
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        let view = NSVisualEffectView()
        view.material = .popover
        view.state = .active
        view.wantsLayer = true
        view.layer?.cornerRadius = 12
        panel.contentView = view
        label.font = .systemFont(ofSize: 15)
        label.isSelectable = false
        view.addSubview(label)
    }

    func show(_ text: String, near caret: NSRect, temporary: Bool = false) {
        dismissal?.invalidate()
        let screens = NSScreen.screens
        guard let screen = screens.first(where: { $0.frame.contains(caret.origin) }) ?? NSScreen.main else { return }
        let area = screen.visibleFrame.insetBy(dx: 8, dy: 8)
        let width = min(440, area.width)
        label.stringValue = text
        label.preferredMaxLayoutWidth = width - 32
        let height = min(area.height, ceil(label.fittingSize.height) + 24)
        let x = caret == .zero ? area.midX - width / 2 : caret.minX
        var y = caret == .zero ? area.minY + 90 : caret.minY - height - 6
        if y < area.minY { y = caret.maxY + 6 }
        panel.setFrame(NSRect(x: max(area.minX, min(area.maxX - width, x)),
                              y: max(area.minY, min(area.maxY - height, y)),
                              width: width, height: height), display: false)
        label.frame = panel.contentView!.bounds.insetBy(dx: 16, dy: 12)
        panel.orderFrontRegardless()
        if temporary {
            dismissal = Timer.scheduledTimer(withTimeInterval: 4, repeats: false) { [weak self] _ in self?.hide() }
        }
    }

    func hide() {
        dismissal?.invalidate()
        label.stringValue = ""
        panel.orderOut(nil)
    }
}
