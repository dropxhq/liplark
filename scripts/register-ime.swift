import Carbon
import Foundation

let url = URL(fileURLWithPath: CommandLine.arguments[1])
let identifier = "org.liplark.inputmethod.LipLark"
guard Bundle(url: url)?.bundleIdentifier == identifier else { exit(2) }
let register = CommandLine.arguments.contains("--register")
if register {
    let status = TISRegisterInputSource(url as CFURL)
    print("TISRegisterInputSource", status)
    guard status == noErr else { exit(1) }
}
func property(_ source: TISInputSource, _ key: CFString) -> AnyObject? {
    guard let ptr = TISGetInputSourceProperty(source, key) else { return nil }
    return Unmanaged<AnyObject>.fromOpaque(ptr).takeUnretainedValue()
}
let filter = [kTISPropertyBundleID as String: identifier] as CFDictionary
let sources = TISCreateInputSourceList(filter, true).takeRetainedValue() as! [TISInputSource]
guard !sources.isEmpty else {
    print("未发现默鸣唇语，请注销并重新登录后检查键盘设置。")
    exit(1)
}
for source in sources {
    if CommandLine.arguments.contains("--enable"),
       property(source, kTISPropertyInputSourceIsEnabled) as? Bool != true {
        let status = TISEnableInputSource(source)
        print("TISEnableInputSource", status)
        guard status == noErr else { exit(1) }
    }
    for key in [kTISPropertyLocalizedName, kTISPropertyInputSourceID, kTISPropertyInputSourceIsEnabled,
                kTISPropertyInputSourceIsSelectCapable, kTISPropertyInputSourceIsSelected] {
        print(key! as String, property(source, key!) ?? "?" as NSString)
    }
}
if CommandLine.arguments.contains("--verify") {
    guard sources.contains(where: {
        property($0, kTISPropertyInputSourceIsEnabled) as? Bool == true &&
        property($0, kTISPropertyInputSourceIsSelectCapable) as? Bool == true
    }) else { exit(1) }
}
