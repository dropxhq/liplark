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
              let selected = read(field, kAXSelectedTextRangeAttribute as CFString) else { return nil }
        range = selected
        pid = owner
    }

    func matches() -> Bool {
        guard let current = Target() else { return false }
        return current.pid == pid && CFEqual(current.field, field) && CFEqual(current.range, range)
    }

    func write(_ text: String) -> Bool {
        matches() && AXUIElementSetAttributeValue(field, selection, text as CFString) == .success
    }
}
