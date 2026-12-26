import Foundation
import Darwin

final class Worker {
    private let process = Process()
    private let commands = Pipe()
    private let events = Pipe()
    var onReply: ((Reply) -> Void)?

    init() throws {
        let resources = Bundle.main.resourceURL!
        let path = try String(contentsOf: resources.appendingPathComponent("python-path"),
                              encoding: .utf8).trimmingCharacters(in: .newlines)
        let models = try String(contentsOf: resources.appendingPathComponent("model-path"),
                                encoding: .utf8).trimmingCharacters(in: .newlines)
        process.environment = ProcessInfo.processInfo.environment.merging(["LIPLARK_MODELS": models]) { _, new in new }
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = ["-B", "-u", "-m", "runtime.service"]
        process.currentDirectoryURL = resources
        process.standardInput = commands
        process.standardOutput = events
        process.standardError = FileHandle.nullDevice
        try process.run()
    }

    func listen() {
        let reader = events.fileHandleForReading
        Task { @MainActor [weak self] in
            do {
                for try await line in reader.bytes.lines {
                    let reply = try JSONDecoder().decode(Reply.self, from: Data(line.utf8))
                    self?.onReply?(reply)
                }
            } catch {
                self?.onReply?(Reply(session: "", seq: 0, kind: "failed", text: "IPC_DECODE: 识别服务协议异常"))
                return
            }
            guard let self else { return }
            let detail = self.process.isRunning ? "WORKER_EOF" : "WORKER_EXIT (\(self.process.terminationStatus))"
            self.onReply?(Reply(session: "", seq: 0, kind: "failed", text: detail))
        }
    }

    func send(_ command: String, _ id: String) {
        do {
            let data = try JSONEncoder().encode(["command": command, "session": id])
            try commands.fileHandleForWriting.write(contentsOf: data + Data([10]))
        } catch {
            close()
        }
    }

    func close(completion: (() -> Void)? = nil) {
        try? commands.fileHandleForWriting.close()
        let child = process
        if child.isRunning {
            child.terminate()
            // A native camera read or decoder can hang. Escalate only while
            // the original Process still reports that it is running.
            DispatchQueue.global().asyncAfter(deadline: .now() + 1) {
                if child.isRunning { kill(child.processIdentifier, SIGKILL) }
            }
        }
        if let completion {
            DispatchQueue.global().async {
                child.waitUntilExit()
                DispatchQueue.main.async { completion() }
            }
        }
    }
}
