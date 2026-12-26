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
    private let keys = Keys()
    private var session = Session()
    private var target: Target?
    private var timer: Timer?
    private var worker: Worker?
    private var ready = false
    private let camera = NSMenuItem(title: "使用摄像头识别", action: #selector(toggle), keyEquivalent: "")
    private var deadline = Date()

    func applicationDidFinishLaunching(_ notification: Notification) {
        item.button?.title = "默鸣"
        let menu = NSMenu()
        menu.addItem(withTitle: "按住 ⌥ 空格 · 松开预览", action: nil, keyEquivalent: "")
        menu.addItem(withTitle: "授权辅助功能…", action: #selector(authorize), keyEquivalent: "").target = self
        camera.target = self
        menu.addItem(camera)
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
        line.isBezeled = false
        line.drawsBackground = false
        view.addSubview(hint)
        view.addSubview(line)
        keys.action = { [weak self] key, down in
            guard let self else { return }
            switch (key, down) {
            case (.trigger, true): self.begin()
            case (.trigger, false): self.finish()
            case (.escape, true): self.cancel()
            case (.enter, true): self.confirm()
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

    @objc private func authorize() {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true]
        _ = AXIsProcessTrustedWithOptions(options as CFDictionary)
    }

    private func begin() {
        guard session.phase == .idle else { return }
        guard AXIsProcessTrusted() else { show("需要辅助功能权限", "点菜单栏「默鸣」授权"); return }
        guard worker == nil || ready else { show("正在准备识别器", "就绪后请重新按住快捷键"); return }
        guard let field = Target() else { show("请选择可写入的普通文本框", "可先试用「文本编辑」"); return }
        guard keys.bind(.escape, kVK_Escape) else { show("Esc 已占用", "无法开始输入"); return }
        target = field
        let id = session.start()!
        deadline = Date().addingTimeInterval(10)
        timer = Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) { [weak self] _ in
            guard let self else { return }
            if self.target?.matches() != true { self.cancel(); return }
            if Date() >= self.deadline { self.cancel(); self.show("已超时", "请重新按住 ⌥ 空格") }
        }
        show(worker == nil ? "模拟模式  ·  松开预览" : "正在开启摄像头  ·  Esc 取消", "请稍候…")
        worker?.send("start", id)
    }

    private func finish() {
        guard session.phase == .capturing else { return }
        session.finish()
        deadline = Date().addingTimeInterval(30)
        show("正在识别  ·  Esc 取消", "请稍候…")
        if let worker {
            worker.send("stop", session.id)
        } else {
            let mock = Reply(session: session.id, seq: 1, kind: "final", text: "你好，这是默鸣输入测试。")
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { self.receive(mock) }
        }
    }

    private func receive(_ reply: Reply) {
        guard session.receive(reply) else { return }
        switch session.phase {
        case .idle:
            clear()
            show("未生成候选", reply.text)
        case .preview:
            guard keys.bind(.enter, kVK_Return) else { cancel(); show("回车键已占用", "请稍后重试"); return }
            deadline = Date().addingTimeInterval(60)
            show("点击可修改  ·  回车写入  ·  Esc 取消", reply.text, editable: true)
        case .capturing, .waiting:
            show("松开预览  ·  Esc 取消", reply.text)
        }
    }

    private func confirm() {
        guard session.phase == .preview else { return }
        let text = line.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let field = target
        let accepted = session.confirm(focusMatches: field?.matches() == true, edited: text)
        clear()
        guard let accepted else { return }
        if field?.write(accepted) != true { show("写入失败", "请检查光标和辅助功能权限") }
    }

    private func clear() {
        timer?.invalidate()
        timer = nil
        keys.clearSession()
        target = nil
        panel.orderOut(nil)
        line.stringValue = ""
    }

    @objc private func cancel() {
        guard session.phase != .idle else { return }
        if session.phase != .preview { worker?.send("cancel", session.id) }
        session.cancel()
        clear()
    }

    func applicationWillTerminate(_ notification: Notification) {
        cancel()
        worker?.close()
    }
}

extension LipLark: NSMenuDelegate {
    func menuWillOpen(_ menu: NSMenu) { cancel() }

    @objc private func toggle() {
        cancel()
        if let current = worker {
            worker = nil
            ready = false
            current.close()
            camera.state = .off
            show("模拟模式", "按住 ⌥ 空格试用")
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
                } else if reply.kind == "failed" {
                    self.toggle()
                    self.show("已返回模拟模式", "检查 Python 环境和权重")
                } else {
                    self.receive(reply)
                }
            }
            service.listen()
        } catch {
            show("启动失败", "请检查本地 Python 环境")
        }
    }
}

signal(SIGPIPE, SIG_IGN)
let app = NSApplication.shared
let delegate = LipLark()
app.setActivationPolicy(.accessory)
app.delegate = delegate
app.run()
