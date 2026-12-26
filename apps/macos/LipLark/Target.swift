import AppKit
import ApplicationServices

private func read(_ element: AXUIElement, _ key: CFString) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, key, &value) == .success else { return nil }
    return value
}

struct Target {
    private let field: AXUIElement
    private let range: CFTypeRef
    private let pid: pid_t
    private let selectedText: String?
    private let fieldValue: String?
    private let selection = kAXSelectedTextAttribute as CFString

    init?() {
        let desktop = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(desktop, 0.15)
        guard let value = read(desktop, kAXFocusedUIElementAttribute as CFString),
              CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        field = value as! AXUIElement
        AXUIElementSetMessagingTimeout(field, 0.15)
        var owner: pid_t = 0
        var writable = DarwinBoolean(false)
        guard AXUIElementGetPid(field, &owner) == .success,
              owner != getpid(), owner == NSWorkspace.shared.frontmostApplication?.processIdentifier,
              read(field, kAXSubroleAttribute as CFString) as? String != "AXSecureTextField",
              AXUIElementIsAttributeSettable(field, selection, &writable) == .success,
              writable.boolValue,
              let selected = read(field, kAXSelectedTextRangeAttribute as CFString),
              CFGetTypeID(selected) == AXValueGetTypeID() else { return nil }
        let axRange = selected as! AXValue
        var offsets = CFRange(location: 0, length: 0)
        guard AXValueGetValue(axRange, .cfRange, &offsets),
              offsets.location >= 0, offsets.length >= 0 else { return nil }
        let originalText = read(field, selection) as? String
        guard offsets.length == 0 || originalText != nil else { return nil }
        let originalValue = read(field, kAXValueAttribute as CFString) as? String
        // A cursor with no selected text requires a readable value to detect
        // changes at the same location. Unsupported controls fail closed.
        guard offsets.length > 0 || originalValue != nil else { return nil }
        selectedText = originalText
        fieldValue = originalValue
        range = selected
        pid = owner
    }

    func matches() -> Bool {
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return false }
        // Query the original application, not the nonactivating preview panel's editor.
        let application = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(application, 0.15)
        guard let focused = read(application, kAXFocusedUIElementAttribute as CFString),
              CFEqual(focused, field),
              read(field, kAXSubroleAttribute as CFString) as? String != "AXSecureTextField",
              let currentRange = read(field, kAXSelectedTextRangeAttribute as CFString),
              CFEqual(currentRange, range),
              (read(field, selection) as? String) == selectedText,
              (read(field, kAXValueAttribute as CFString) as? String) == fieldValue else { return false }
        return true
    }

    func write(_ text: String) -> Bool {
        matches() && AXUIElementSetAttributeValue(field, selection, text as CFString) == .success
    }
}
