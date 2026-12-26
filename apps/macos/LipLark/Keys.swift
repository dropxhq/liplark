import Carbon

enum Key: UInt32 { case trigger = 1, escape, enter }

final class Keys {
    var action: ((Key, Bool) -> Void)?
    private var registered = [Key: EventHotKeyRef]()
    private let signature: UInt32 = 0x4C4C524B

    init() {
        var events = [UInt32(kEventHotKeyPressed), UInt32(kEventHotKeyReleased)].map {
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: $0)
        }
        InstallEventHandler(GetApplicationEventTarget(), { _, event, context in
            guard let event, let context else { return OSStatus(eventNotHandledErr) }
            let keys = Unmanaged<Keys>.fromOpaque(context).takeUnretainedValue()
            var id = EventHotKeyID()
            guard GetEventParameter(event, EventParamName(kEventParamDirectObject),
                                    EventParamType(typeEventHotKeyID), nil,
                                    MemoryLayout<EventHotKeyID>.size, nil, &id) == noErr,
                  id.signature == keys.signature, let key = Key(rawValue: id.id) else {
                return OSStatus(eventNotHandledErr)
            }
            keys.action?(key, GetEventKind(event) == kEventHotKeyPressed)
            return noErr
        }, events.count, &events, Unmanaged.passUnretained(self).toOpaque(), nil)
    }

    func bind(_ key: Key, _ code: Int, modifiers: Int = 0) -> Bool {
        var ref: EventHotKeyRef?
        let id = EventHotKeyID(signature: signature, id: key.rawValue)
        guard RegisterEventHotKey(UInt32(code), UInt32(modifiers), id,
                                  GetApplicationEventTarget(), 0, &ref) == noErr else { return false }
        registered[key] = ref
        return true
    }

    func clearSession() {
        for key in [Key.escape, .enter] {
            if let ref = registered.removeValue(forKey: key) { UnregisterEventHotKey(ref) }
        }
    }
}
