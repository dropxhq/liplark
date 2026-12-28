import InputMethodKit

signal(SIGPIPE, SIG_IGN)
let application = NSApplication.shared
let bundle = Bundle.main
let name = bundle.object(forInfoDictionaryKey: "InputMethodConnectionName") as! String
let server = IMKServer(name: name, bundleIdentifier: bundle.bundleIdentifier!)!
withExtendedLifetime(server) { application.run() }
