import InputMethodKit
import Carbon
import AVFoundation

@objc(LipLarkInputController)
final class LipLarkInputController: IMKInputController {
    private lazy var engine = InputEngine { [weak self] in self?.client() }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        engine.activate()
    }

    override func deactivateServer(_ sender: Any!) {
        engine.detach()
        super.deactivateServer(sender)
    }

    override func inputControllerWillClose() {
        engine.detach()
        super.inputControllerWillClose()
    }

    override func commitComposition(_ sender: Any!) { engine.reset() }

    override func recognizedEvents(_ sender: Any!) -> Int { Int(NSEvent.EventTypeMask.keyDown.rawValue) }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event else { return false }
        return engine.handle(event)
    }
}

protocol RecognitionProcess: AnyObject {
    var onReply: ((Reply) -> Void)? { get set }
    func listen()
    func send(_ command: String, _ id: String)
    func close(completion: (() -> Void)?)
}

extension Worker: RecognitionProcess {}

final class InputEngine {
    private static weak var current: InputEngine?
    private let client: () -> IMKTextInput?

    private let makeWorker: () throws -> RecognitionProcess
    private let cameraStatus: () -> AVAuthorizationStatus

    init(makeWorker: @escaping () throws -> RecognitionProcess = { try Worker() },
         cameraStatus: @escaping () -> AVAuthorizationStatus = { AVCaptureDevice.authorizationStatus(for: .video) },
         client: @escaping () -> IMKTextInput?) {
        self.makeWorker = makeWorker
        self.cameraStatus = cameraStatus
        self.client = client
    }

    private lazy var panel = CandidatePanel()
    private var session = Session()
    private var worker: RecognitionProcess?
    private var loaded = false
    private var simulation = false
    private var recording = false
    private var busy: String?
    // Some IMK proxies return a fresh uniqueClientIdentifierString on every call.
    // Keep the session bound to the original proxy without retaining its document.
    private weak var activeClient: AnyObject?
    private var range = NSRange(location: NSNotFound, length: 0)
    private var caret = NSRect.zero
    private var deadline: Timer?
    private var observer: NSObjectProtocol?

    func activate() {
        if Self.current !== self { Self.current?.detach() }
        Self.current = self
        if observer == nil {
            observer = NSWorkspace.shared.notificationCenter.addObserver(
                forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
            ) { [weak self] _ in self?.reset() }
        }
    }

    func detach() {
        if Self.current === self { Self.current = nil }
        if let observer { NSWorkspace.shared.notificationCenter.removeObserver(observer) }
        observer = nil
        reset()
    }

    func reset(_ message: String? = nil) {
        deadline?.invalidate()
        session.cancel()
        activeClient = nil
        recording = false
        busy = nil
        loaded = false
        let old = worker
        worker = nil
        old?.close(completion: nil)
        panel.hide()
        if let message { panel.show(message, near: caret, temporary: true) }
    }

    private func arm(_ seconds: TimeInterval) {
        deadline?.invalidate()
        let id = session.id
        deadline = Timer.scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in
            guard let self, self.session.id == id else { return }
            self.reset("输入超时，已取消")
        }
    }

    private func matches() -> Bool {
        guard Self.current === self, let input = client(), range.location != NSNotFound else { return false }
        return (input as AnyObject) === activeClient && input.selectedRange() == range && Self.current === self
    }

    private func launch() {
        do {
            let service = try makeWorker()
            worker = service
            service.onReply = { [weak self, weak service] reply in
                guard let self, let service, self.worker === service, Self.current === self else { return }
                switch reply.kind {
                case "ready":
                    guard !self.loaded, reply.session.isEmpty else { return }
                    self.loaded = true
                    self.capture()
                case "failed", "startup_error": self.reset(reply.text)
                case "idle":
                    if self.busy == reply.session { self.busy = nil }
                default: self.receive(reply)
                }
            }
            arm(90)
            panel.show("正在加载本地模型 · Esc 取消", near: caret)
            service.listen()
        } catch {
            reset("无法启动识别服务，请检查 Python 环境")
        }
    }

    private func capture() {
        guard matches(), session.phase == .capturing, let worker else { reset(); return }
        busy = session.id
        arm(10)
        panel.show("等待有效嘴部画面 · Esc 取消", near: caret)
        worker.send("start", session.id)
    }

    private func start(_ input: IMKTextInput, mock: Bool) {
        simulation = mock
        activeClient = input as AnyObject
        range = input.selectedRange()
        caret = .zero
        guard range.location != NSNotFound else { reset("当前输入框未提供选区"); return }
        _ = input.attributes(forCharacterIndex: range.location, lineHeightRectangle: &caret)
        guard matches(), let id = session.start() else { reset(); return }
        if mock {
            session.finish()
            receive(Reply(session: id, seq: 1, kind: "final", text: "你好，这是默鸣输入测试。",
                          alternatives: ["你好，这是默鸣。", "你好，正在测试唇语输入。"]))
            return
        }
        switch cameraStatus() {
        case .authorized:
            if loaded { capture() } else { launch() }
        case .notDetermined:
            reset("允许摄像头访问后，再按 ⌥ 回车开始")
            AVCaptureDevice.requestAccess(for: .video) { _ in }
        default: reset("请在系统设置 → 隐私与安全性 → 摄像头中允许默鸣唇语")
        }
    }

    private func receive(_ reply: Reply) {
        guard session.receive(reply) else { return }
        guard matches() else { reset(); return }
        switch session.phase {
        case .idle: reset(reply.text)
        case .preview:
            arm(60)
            preview()
        case .capturing, .waiting:
            if reply.kind == "capture_ready" && session.phase == .capturing {
                recording = true
                arm(10)
            }
            let hint = session.phase == .waiting ? "正在识别" : (recording ? "⌥ 回车结束" : "等待有效画面")
            panel.show("\(hint) · Esc 取消\n\(reply.text)", near: caret)
        }
    }

    private func preview() {
        let lines = session.drafts.enumerated().map { i, text in
            "\(session.selected == i ? "●" : "○")  \(i + 1)   \(text)"
        }
        let mode = simulation ? "模拟" : "唇语"
        panel.show(([mode + " · 数字选句 · 空格或回车确认 · Esc 取消"] + lines).joined(separator: "\n"), near: caret)
    }

    func handle(_ event: NSEvent) -> Bool {
        guard event.type == .keyDown else { return false }
        let flags = event.modifierFlags.intersection([.command, .control, .option, .shift])
        let code = Int(event.keyCode)
        let trigger = code == kVK_Return && (flags == .option || flags == [.option, .shift])
        // IMK can reconnect an existing document after the server restarts
        // without first delivering activateServer. Only a fresh trigger may bind it.
        if Self.current !== self {
            guard trigger, !event.isARepeat, session.phase == .idle else { return false }
            activate()
        }
        guard let input = client() else { return false }
        if trigger {
            guard !event.isARepeat else { return true }
            if session.phase == .idle {
                if busy != nil { reset("上一句正在结束，请重试"); return true }
                start(input, mock: flags.contains(.shift))
            } else if recording && session.phase == .capturing && matches() {
                recording = false
                session.finish()
                arm(30)
                panel.show("正在识别 · Esc 取消", near: caret)
                worker?.send("stop", session.id)
            } else {
                reset("已取消本句")
            }
            return true
        }
        guard session.phase != .idle else { return false }
        if code == kVK_Escape { reset(); return true }
        if flags.isEmpty && (code == kVK_Return || code == kVK_Space) && session.phase != .preview {
            return true
        }
        if session.phase == .preview && flags.isEmpty {
            if let index = [kVK_ANSI_1, kVK_ANSI_2, kVK_ANSI_3].firstIndex(of: code) {
                _ = session.select(index, editing: session.candidate)
                preview()
                return true
            }
            if code == kVK_Return || code == kVK_Space {
                guard !event.isARepeat, matches(), input.selectedRange() == range,
                      let text = session.confirm(focusMatches: Self.current === self) else { reset(); return true }
                deadline?.invalidate()
                panel.hide()
                input.insertText(text, replacementRange: NSRange(location: NSNotFound, length: 0))
                return true
            }
        }
        reset()
        return false
    }
}
