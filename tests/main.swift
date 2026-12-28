import Foundation

var session = Session()
let first = session.start()!
func reply(_ id: String, _ seq: Int, _ kind: String, _ text: String = "你好") -> Reply {
    Reply(session: id, seq: seq, kind: kind, text: text)
}
precondition(session.start() == nil)
precondition(session.receive(reply(first, 1, "capture_ready", "就绪")))
precondition(session.receive(reply(first, 2, "partial")))
precondition(!session.receive(reply(first, 1, "partial")))
precondition(!session.receive(reply(first, 3, "final")))
session.finish()
precondition(session.receive(reply(first, 3, "final")))
precondition(!session.receive(reply(first, 4, "partial")))
precondition(session.confirm(focusMatches: false) == nil)
let second = session.start()!
session.finish()
precondition(!session.receive(reply(first, 5, "final")))
precondition(!session.receive(reply(second, 1, "final", " ")))
precondition(session.receive(reply(second, 2, "final")))
precondition(session.confirm(focusMatches: true) == "你好")
precondition(session.confirm(focusMatches: true) == nil)
let third = session.start()!
session.finish()
session.cancel()
precondition(!session.receive(reply(third, 1, "final")))
precondition(session.confirm(focusMatches: true) == nil)
let fourth = session.start()!
precondition(session.receive(reply(fourth, 1, "partial")))
precondition(session.receive(reply(fourth, 2, "status", "等待")))
session.finish()
precondition(session.receive(reply(fourth, 3, "empty")))
precondition(session.phase == .idle && session.candidate.isEmpty)
let fifth = session.start()!
session.finish()
precondition(session.receive(reply(fifth, 1, "final")))
precondition(session.confirm(focusMatches: true, edited: " 修改 ") == "修改")
print("Session checks passed")

let legacy = try JSONDecoder().decode(Reply.self, from: Data(
    #"{"session":"old","seq":1,"kind":"final","text":"旧版"}"#.utf8))
precondition(legacy.alternatives == nil)
let sixth = session.start()!
let multi = try JSONDecoder().decode(Reply.self, from: Data(
    #"{"session":"\#(sixth)","seq":2,"kind":"final","text":"甲","alternatives":[" ","甲"," 乙 ","丙","丁"]}"#.utf8))
precondition(session.select(1, editing: "未定稿") == nil)
session.finish()
precondition(session.receive(multi))
precondition(session.drafts == ["甲", "乙", "丙"])
precondition(session.select(3, editing: "无效") == nil)
precondition(session.select(1, editing: "改甲") == "乙")
precondition(!session.receive(reply(sixth, 3, "final")))
precondition(session.select(0, editing: "改乙") == "改甲")
precondition(session.select(1, editing: "改甲") == "改乙")
precondition(session.confirm(focusMatches: true) == "改乙")
precondition(session.drafts.isEmpty && session.confirm(focusMatches: true) == nil)
for changedFocus in [true, false] {
    let id = session.start()!
    session.finish()
    precondition(!session.receive(multi))
    precondition(session.receive(Reply(session: id, seq: 1, kind: "final", text: "甲", alternatives: ["乙"])))
    precondition(session.select(1, editing: "改甲") == "乙")
    if !changedFocus { session.cancel() }
    precondition(session.confirm(focusMatches: !changedFocus) == nil)
    precondition(session.drafts.isEmpty && session.selected == 0)
}
print("Candidate checks passed")
