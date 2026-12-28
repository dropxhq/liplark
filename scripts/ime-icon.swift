import AppKit

let image = NSImage(size: NSSize(width: 18, height: 18))
image.lockFocus()
NSColor.black.setFill()
NSAttributedString(string: "默", attributes: [.font: NSFont.systemFont(ofSize: 15, weight: .medium)])
    .draw(at: NSPoint(x: 1, y: 0))
image.unlockFocus()
try image.tiffRepresentation!.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
