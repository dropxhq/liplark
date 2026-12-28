import InputMethodKit
import Carbon

final class Field: NSObject, IMKTextInput {
    var range = NSRange(location: 0, length: 0)
    var output: [String] = []
    func selectedRange() -> NSRange { range }
    func insertText(_ text: Any!, replacementRange: NSRange) {
        precondition(replacementRange.location == NSNotFound)
        output.append(text as! String)
    }
    func attributes(forCharacterIndex index: Int, lineHeightRectangle rect: NSRectPointer!) -> [AnyHashable: Any]! { [:] }
}

extension Field {
    func setMarkedText(_ text: Any!, selectionRange: NSRange, replacementRange: NSRange) { fatalError() }
    func markedRange() -> NSRange { NSRange(location: NSNotFound, length: 0) }
    func attributedSubstring(from range: NSRange) -> NSAttributedString! { nil }
    func length() -> Int { 0 }
    func characterIndex(for point: NSPoint, tracking mode: IMKLocationToOffsetMappingMode,
                        inMarkedRange flag: UnsafeMutablePointer<ObjCBool>!) -> Int { 0 }
    func validAttributesForMarkedText() -> [Any]! { [] }
    func overrideKeyboard(withKeyboardNamed name: String!) {}
    func selectMode(_ mode: String!) {}
    func supportsUnicode() -> Bool { true }
    func bundleIdentifier() -> String! { "org.liplark.test" }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String! { UUID().uuidString }
    func string(from range: NSRange, actualRange: NSRangePointer!) -> String! { nil }
    func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer!) -> NSRect { .zero }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let field = Field()
let server = IMKServer(name: "org.liplark.test.\(getpid())", bundleIdentifier: Bundle.main.bundleIdentifier!)!
precondition(NSClassFromString("LipLarkInputController") == LipLarkInputController.self)
final class FakeWorker: RecognitionProcess {
    var onReply: ((Reply) -> Void)?
    var commands = [String]()
    var closed = false
    var id = ""
    func listen() { reply(0, "ready") }
    func send(_ command: String, _ id: String) {
        if command == "stop" { precondition(id == self.id) }
        self.id = id
        commands.append(command)
    }
    func close(completion: (() -> Void)?) { closed = true }
    func reply(_ seq: Int, _ kind: String, _ text: String = "") {
        onReply?(Reply(session: id, seq: seq, kind: kind, text: text))
    }
}
var currentField = field
var process = FakeWorker()
let controller = InputEngine(makeWorker: { process }, cameraStatus: { .authorized }) { currentField }
func press(_ code: Int, _ flags: NSEvent.ModifierFlags = []) -> Bool {
    let event = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
        windowNumber: 0, context: nil, characters: "", charactersIgnoringModifiers: "",
        isARepeat: false, keyCode: UInt16(code))!
    return controller.handle(event)
}
func mock() { precondition(press(kVK_Return, [.shift, .option])) }
// A reconnected client may start with a key event before activation.
precondition(!press(kVK_ANSI_A))
mock()
precondition(press(kVK_ANSI_2) && field.output.isEmpty)
precondition(press(kVK_Space))
precondition(field.output == ["你好，这是默鸣。"])
precondition(!press(kVK_Return))
mock()
precondition(press(kVK_Escape))
precondition(!press(kVK_Return))
mock()
field.range.location = 1
precondition(press(kVK_Return))
mock()
controller.reset()
precondition(!press(kVK_Return))
mock()
controller.detach()
precondition(!press(kVK_Return))
precondition(field.output.count == 1)
controller.activate()
mock()
currentField = Field()
currentField.range = field.range
precondition(press(kVK_Return))
precondition(currentField.output.isEmpty)
currentField = field
precondition(press(kVK_Return, .option))
precondition(process.commands == ["start"])
process.reply(1, "capture_ready")
process.reply(2, "partial", "未定稿")
precondition(press(kVK_Return, .option))
precondition(process.commands == ["start", "stop"])
precondition(press(kVK_Return))
precondition(field.output.count == 1)
process.reply(3, "final", "确认")
process.reply(4, "idle")
precondition(press(kVK_Return))
precondition(field.output == ["你好，这是默鸣。", "确认"])
precondition(press(kVK_Return, .option))
process.reply(1, "capture_ready")
precondition(press(kVK_Return, .option))
let late = process
controller.detach()
precondition(late.closed)
process = FakeWorker()
controller.activate()
precondition(press(kVK_Return, .option))
late.reply(5, "final", "迟到")
precondition(press(kVK_Escape))
precondition(process.closed && field.output.count == 2)
controller.detach()
print("IMK engine checks passed")
