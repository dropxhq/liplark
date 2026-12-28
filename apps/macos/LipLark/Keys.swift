import Carbon

enum Key: UInt32 { case trigger = 1, escape, enter, first, second, third }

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

    func bindChoices(_ count: Int) -> Bool {
        let choices: [(Key, Int)] = [(.first, kVK_ANSI_1), (.second, kVK_ANSI_2), (.third, kVK_ANSI_3)]
        for (key, code) in choices.prefix(count) {
            if !bind(key, code, modifiers: optionKey) {
                unbind(choices.map { $0.0 })
                return false
            }
        }
        return true
    }

    func clearSession() {
        unbind([.escape, .enter, .first, .second, .third])
    }

    private func unbind(_ keys: [Key]) {
        for key in keys {
            if let ref = registered.removeValue(forKey: key) { UnregisterEventHotKey(ref) }
        }
    }
}
