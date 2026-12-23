import AppKit
import ApplicationServices

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func attribute(_ element: AXUIElement, _ name: CFString) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, name, &value) == .success else { return nil }
    return value
}

func focusedField() -> AXUIElement? {
    let desktop = AXUIElementCreateSystemWide()
    guard let value = attribute(desktop, kAXFocusedUIElementAttribute as CFString),
          CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
    return (value as! AXUIElement)
}

let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true]
guard AXIsProcessTrustedWithOptions(options as CFDictionary) else {
    fail("请在系统设置 → 隐私与安全性 → 辅助功能中授权启动程序，然后重新运行。")
}
FileHandle.standardError.write(Data("请在 5 秒内点击目标输入框。\n".utf8))
Thread.sleep(forTimeInterval: 5)
let selection = kAXSelectedTextAttribute as CFString
var editable = DarwinBoolean(false)
guard let target = focusedField(),
      attribute(target, kAXSubroleAttribute as CFString) as? String != "AXSecureTextField",
      AXUIElementIsAttributeSettable(target, selection, &editable) == .success,
      editable.boolValue else { fail("当前输入框不支持写入选中文字，请在文本编辑等应用中重新启动。") }
print("ready")
fflush(stdout)
while let line = readLine() {
    guard let current = focusedField(), CFEqual(current, target) else {
        fail("目标输入框已失去焦点，已停止输入。")
    }
    guard AXUIElementSetAttributeValue(target, selection, line as CFString) == .success else {
        fail("应用拒绝写入，已停止输入。")
    }
    print("ok")
    fflush(stdout)
}
