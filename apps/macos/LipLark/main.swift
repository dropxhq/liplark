import AppKit
import Carbon
import AVFoundation

private final class PreviewPanel: NSPanel {
    override var canBecomeKey: Bool { true }
}

final class LipLark: NSObject, NSApplicationDelegate {
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let panel = PreviewPanel(contentRect: NSRect(x: 0, y: 0, width: 420, height: 112),
                                styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
    private let hint = NSTextField(labelWithString: "")
    private let line = NSTextField(string: "")
    private var choices = [NSButton]()
    private var choiceKeys = false
    private let keys = Keys()
    private var session = Session()
    private var target: Target?
    private var timer: Timer?
    private var worker: Worker?
    private var ready = false
    private var workerSession: String?
    private var workerStopping = false
    private var cameraRequested = false
    private var captureReady = false
    private let accessibility = NSMenuItem(title: "打开辅助功能设置…", action: #selector(authorize), keyEquivalent: "")
    private let camera = NSMenuItem(title: "使用摄像头识别", action: #selector(toggle), keyEquivalent: "")
    private var deadline = Date()

    func applicationDidFinishLaunching(_ notification: Notification) {
        item.button?.title = "默鸣"
        let menu = NSMenu()
        menu.addItem(withTitle: "按住 ⌥ 空格 · 松开预览", action: nil, keyEquivalent: "")
        accessibility.target = self
        menu.addItem(accessibility)
        menu.addItem(withTitle: "在访达中显示默鸣", action: #selector(revealApp), keyEquivalent: "").target = self
        camera.target = self
        menu.addItem(camera)
        menu.addItem(withTitle: "使用模拟候选", action: #selector(useMock), keyEquivalent: "").target = self
        menu.addItem(withTitle: "取消当前输入", action: #selector(cancel), keyEquivalent: "").target = self
        menu.addItem(.separator())
        menu.addItem(withTitle: "退出默鸣", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.menu = menu
        menu.delegate = self
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        let view = NSVisualEffectView(frame: panel.contentView!.bounds)
        view.material = .popover
        view.state = .active
        view.wantsLayer = true
        view.layer?.cornerRadius = 16
        view.layer?.masksToBounds = true
        panel.contentView = view
        hint.frame = NSRect(x: 18, y: 68, width: 384, height: 24)
        hint.textColor = .secondaryLabelColor
        line.frame = NSRect(x: 18, y: 18, width: 384, height: 38)
        line.font = .systemFont(ofSize: 21, weight: .medium)
        line.usesSingleLineMode = true
        line.delegate = self
        line.isBezeled = false
        line.drawsBackground = false
        view.addSubview(hint)
        view.addSubview(line)
        for index in 0..<3 {
            let button = NSButton(radioButtonWithTitle: "", target: self, action: #selector(selectChoice(_:)))
            button.tag = index
            button.isHidden = true
            button.cell?.lineBreakMode = .byTruncatingTail
            view.addSubview(button)
            choices.append(button)
        }
        keys.action = { [weak self] key, down in
            guard let self else { return }
            switch (key, down) {
            case (.trigger, true): self.begin()
            case (.trigger, false): self.finish()
            case (.escape, true): self.cancel()
            case (.enter, true): self.confirm()
            case (.first, true): self.choose(0)
            case (.second, true): self.choose(1)
            case (.third, true): self.choose(2)
            default: break
            }
        }
        if !keys.bind(.trigger, kVK_Space, modifiers: optionKey) {
            show("快捷键冲突", "请检查 ⌥ 空格的占用情况")
        } else {
            show("默鸣  ·  模拟模式", "在文本框按住 ⌥ 空格试用")
        }
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(cancel),
            name: NSWorkspace.didActivateApplicationNotification, object: nil)
    }

    @objc private func selectChoice(_ sender: NSButton) { choose(sender.tag) }

    private func choose(_ index: Int) {
        guard session.phase == .preview, index != session.selected else { return }
        guard target?.matches() == true else { cancel(); return }
        let draft = line.currentEditor()?.string ?? line.stringValue
        guard let next = session.select(index, editing: draft) else { return }
        panel.makeFirstResponder(nil)
        line.stringValue = next
        updateChoices()
    }

    private func updateChoices() {
        let count = session.drafts.count > 1 ? session.drafts.count : 0
        let extra = CGFloat(count * 28)
        // Keep the lower edge clear of the Dock as the list expands.
        panel.setFrame(NSRect(origin: panel.frame.origin, size: NSSize(width: 420, height: 112 + extra)),
                       display: false)
        hint.frame.origin.y = 68 + extra
        line.frame.origin.y = 18 + extra
        for button in choices {
            let i = button.tag
            button.isHidden = i >= count
            button.title = ""
            button.state = .off
            if i < count {
                button.frame = NSRect(x: 18, y: 12 + CGFloat(count - i - 1) * 28, width: 384, height: 24)
                let prefix = choiceKeys ? "⌥\(i + 1)  " : ""
                button.title = prefix + (session.drafts[i].isEmpty ? "（已清空）" : session.drafts[i])
                button.state = i == session.selected ? .on : .off
            }
        }
    }

    private func show(_ title: String, _ text: String, editable: Bool = false) {
        hint.stringValue = title
        line.isEditable = editable
        line.stringValue = text
        if !panel.isVisible, let screen = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) {
            let area = screen.visibleFrame
            panel.setFrameOrigin(NSPoint(x: area.midX - 210, y: area.minY + 90))
        }
        panel.orderFrontRegardless()
        if session.phase == .idle {
            let message = title
            DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
                if self.session.phase == .idle && self.hint.stringValue == message { self.panel.orderOut(nil) }
            }
        }
    }

    @objc private func revealApp() {
        NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
    }

    @objc private func authorize() {
        // The system trust prompt can be suppressed after the first request.
        // Open the privacy pane directly on every click, including retries.
        let pane = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
        if !NSWorkspace.shared.open(pane) {
            show("请手动打开系统设置", "隐私与安全性 → 辅助功能")
        }
    }

    private func begin() {
        guard session.phase == .idle else { return }
        guard AXIsProcessTrusted() else { show("需要辅助功能权限", "默鸣 → 打开辅助功能设置…"); return }
        guard !workerStopping, worker == nil || ready else { show("正在准备识别器", "就绪后请重新按住快捷键"); return }
        guard !cameraRequested || worker != nil else { show("识别服务不可用", "请从菜单重新启用摄像头识别"); return }
        guard workerSession == nil else { show("上一句正在释放资源", "请稍后再试"); return }
        guard let field = Target() else { show("请选择可写入的普通文本框", "可先试用「文本编辑」"); return }
        guard keys.bind(.escape, kVK_Escape) else { show("Esc 已占用", "无法开始输入"); return }
        target = field
        let id = session.start()!
        captureReady = worker == nil
        deadline = Date().addingTimeInterval(10)
        timer = Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) { [weak self] _ in
            guard let self else { return }
            if self.target?.matches() != true { self.cancel(); return }
            if Date() >= self.deadline { self.cancel(); self.show("已超时", "请重新按住 ⌥ 空格") }
        }
        show(worker == nil ? "模拟模式  ·  松开预览" : "正在开启摄像头  ·  Esc 取消", "请稍候…")
        if let worker {
            workerSession = id
            worker.send("start", id)
        }
    }

    private func finish() {
        guard session.phase == .capturing else { return }
        if !captureReady {
            cancel()
            show("摄像头尚未就绪", "请等采集提示后再开始输入")
            return
        }
        session.finish()
        deadline = Date().addingTimeInterval(30)
        show("正在识别  ·  Esc 取消", "请稍候…")
        if let worker {
            worker.send("stop", session.id)
        } else {
            let mock = Reply(session: session.id, seq: 1, kind: "final", text: "你好，这是默鸣输入测试。",
                             alternatives: ["你好，这是默鸣。", "你好，正在测试唇语输入。"])
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { self.receive(mock) }
        }
    }

    private func receive(_ reply: Reply) {
        guard session.receive(reply) else { return }
        switch session.phase {
        case .idle:
            abandonWorkerSession(reply.session)
            clear()
            show("未生成候选", reply.text)
        case .preview:
            guard keys.bind(.enter, kVK_Return) else { cancel(); show("回车键已占用", "请稍后重试"); return }
            deadline = Date().addingTimeInterval(60)
            choiceKeys = session.drafts.count > 1 && keys.bindChoices(session.drafts.count)
            updateChoices()
            show("点击文字修改  ·  回车写入  ·  Esc 取消", session.candidate, editable: true)
        case .capturing:
            if reply.kind == "capture_ready" && !captureReady {
                captureReady = true
                deadline = Date().addingTimeInterval(10)
            }
            show(captureReady ? "松开预览  ·  Esc 取消" : "等待有效画面  ·  Esc 取消", reply.text)
        case .waiting:
            show("正在识别  ·  Esc 取消", reply.text)
        }
    }

    private func confirm() {
        guard session.phase == .preview else { return }
        // Read the live field editor, including edits not yet committed to NSTextField.
        let text = (line.currentEditor()?.string ?? line.stringValue).trimmingCharacters(in: .whitespacesAndNewlines)
        let field = target
        let accepted = session.confirm(focusMatches: field?.matches() == true, edited: text)
        clear()
        guard let accepted else { return }
        if field?.write(accepted) != true { show("写入失败", "目标文本或选区已变化，请重新输入") }
    }

    private func clear() {
        timer?.invalidate()
        timer = nil
        keys.clearSession()
        target = nil
        panel.makeFirstResponder(nil)
        panel.orderOut(nil)
        line.stringValue = ""
        updateChoices()
        captureReady = false
    }

    @objc private func cancel() {
        guard session.phase != .idle else { return }
        abandonWorkerSession(session.id)
        session.cancel()
        clear()
    }

    private func abandonWorkerSession(_ id: String) {
        guard workerSession == id, let current = worker else { return }
        current.send("cancel", id)
        // A blocked camera read/native inference may never observe the cancellation.
        // Only an idle ack releases the busy slot; a watchdog replaces a stuck worker.
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self, weak current] in
            guard let self, let current, self.worker === current,
                  self.workerSession == id else { return }
            self.stopWorker(current, restart: true, message: "识别服务未及时释放，正在重启")
        }
    }

    private func stopWorker(_ current: Worker, restart: Bool, message: String) {
        guard worker === current else { return }
        worker = nil
        workerSession = nil
        ready = false
        workerStopping = true
        camera.isEnabled = false
        cancel()
        show(restart ? "正在恢复识别器" : "正在关闭识别器", message)
        current.close { [weak self] in
            guard let self else { return }
            self.workerStopping = false
            self.camera.isEnabled = true
            if restart {
                self.startWorker()
            } else {
                self.camera.state = .off
                self.show(self.cameraRequested ? "识别服务已停止" : "模拟模式", message)
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        cancel()
        worker?.close()
    }
}

extension LipLark: NSTextFieldDelegate {
    func controlTextDidChange(_ notification: Notification) {
        guard session.phase == .preview, session.drafts.count > 1 else { return }
        let index = session.selected
        let text = line.currentEditor()?.string ?? line.stringValue
        let prefix = choiceKeys ? "⌥\(index + 1)  " : ""
        choices[index].title = prefix + (text.isEmpty ? "（已清空）" : text)
    }
}

extension LipLark: NSMenuDelegate {
    func menuWillOpen(_ menu: NSMenu) {
        cancel()
        accessibility.title = AXIsProcessTrusted() ? "辅助功能已授权 · 打开设置…" : "打开辅助功能设置…"
    }

    @objc private func useMock() {
        guard !workerStopping else { return }
        cameraRequested = false
        cancel()
        if let current = worker {
            stopWorker(current, restart: false, message: "按住 ⌥ 空格试用")
        } else {
            show("模拟模式", "按住 ⌥ 空格试用")
        }
    }

    @objc private func toggle() {
        guard !workerStopping else { return }
        cancel()
        if let current = worker {
            cameraRequested = false
            stopWorker(current, restart: false, message: "按住 ⌥ 空格试用")
            return
        }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async {
                    if granted { self.toggle() }
                    else { self.show("需要摄像头权限", "请在系统设置中授权") }
                }
            }
            return
        case .authorized: break
        default:
            show("需要摄像头权限", "请在系统设置中授权")
            return
        }
        startWorker()
    }

    private func startWorker() {
        cameraRequested = true
        do {
            let service = try Worker()
            worker = service
            camera.state = .on
            show("正在加载本地模型", "摄像头仅在按住时启动")
            service.onReply = { [weak self, weak service] reply in
                guard let self, let service, self.worker === service else { return }
                if reply.kind == "ready" && reply.session.isEmpty {
                    self.ready = true
                    self.show("摄像头模式已就绪", "按住 ⌥ 空格开始")
                } else if reply.kind == "failed" || reply.kind == "startup_error" {
                    self.stopWorker(service, restart: false, message: reply.text)
                } else if reply.kind == "idle" {
                    if self.workerSession == reply.session {
                        self.workerSession = nil
                    }
                } else {
                    self.receive(reply)
                }
            }
            service.listen()
            DispatchQueue.main.asyncAfter(deadline: .now() + 90) { [weak self, weak service] in
                guard let self, let service, self.worker === service, !self.ready else { return }
                self.stopWorker(service, restart: false, message: "MODEL_TIMEOUT: 模型加载超时")
            }
        } catch {
            camera.state = .off
            show("启动失败", "PYTHON_START: 请检查本地 Python 环境")
        }
    }
}

signal(SIGPIPE, SIG_IGN)
let app = NSApplication.shared
let delegate = LipLark()
app.setActivationPolicy(.accessory)
app.delegate = delegate
app.run()
