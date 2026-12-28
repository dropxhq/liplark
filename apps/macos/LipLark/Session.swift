import Foundation

struct Reply: Codable {
    let session: String
    let seq: Int
    let kind: String
    let text: String
    var alternatives: [String]?
}

struct Session {
    enum Phase { case idle, capturing, waiting, preview }
    private(set) var phase = Phase.idle
    private(set) var id = ""
    private(set) var sequence = 0
    private(set) var candidate = ""

    private(set) var drafts: [String] = []
    private(set) var selected = 0

    mutating func select(_ index: Int, editing text: String) -> String? {
        guard phase == .preview, drafts.indices.contains(index), index != selected else { return nil }
        drafts[selected] = text
        selected = index
        candidate = drafts[index]
        return candidate
    }

    mutating func start() -> String? {
        guard phase == .idle else { return nil }
        id = UUID().uuidString
        phase = .capturing
        return id
    }

    mutating func finish() {
        if phase == .capturing { phase = .waiting }
    }

    mutating func receive(_ reply: Reply) -> Bool {
        guard phase == .capturing || phase == .waiting,
              reply.session == id, reply.seq > sequence else { return false }
        switch reply.kind {
        case "partial", "status", "capture_ready":
            break
        case "final":
            guard phase == .waiting, !reply.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            else { return false }
            drafts = [reply.text]
            for value in reply.alternatives ?? [] {
                let text = value.trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty && !drafts.contains(text) { drafts.append(text) }
                if drafts.count == 3 { break }
            }
            phase = .preview
        case "error", "empty":
            cancel()
            return true
        default:
            return false
        }
        sequence = reply.seq
        candidate = reply.text
        return true
    }

    mutating func cancel() {
        self = Session()
    }

    mutating func confirm(focusMatches: Bool, edited: String? = nil) -> String? {
        defer { cancel() }
        guard focusMatches, phase == .preview else { return nil }
        let text = (edited ?? candidate).trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }
}
