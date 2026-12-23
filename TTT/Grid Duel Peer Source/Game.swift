import Foundation
import Network
import Combine
import OSLog

private let log = Logger(subsystem: "local.gridduel.mac", category: "Nearby")

struct Board {
    static let lines = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]]
    var cells = Array(repeating: "", count: 9)
    var count = 0
    var next: String { count.isMultiple(of: 2) ? "X" : "O" }
    var line: [Int] {
        Self.lines.first { group in
            let mark = cells[group[0]]
            return !mark.isEmpty && group.allSatisfy { cells[$0] == mark }
        } ?? []
    }
    var winner: String? { line.first.map { cells[$0] } }
    var over: Bool { count == 9 || winner != nil }
    mutating func play(_ i: Int) -> Bool {
        guard cells.indices.contains(i), cells[i].isEmpty, !over else { return false }
        cells[i] = next
        count += 1
        return true
    }
}

struct Packet: Codable {
    let type: String
    let round: Int
    let value: Int
    init(_ type: String, _ round: Int = 0, _ value: Int = 0) {
        self.type = type
        self.round = round
        self.value = value
    }
}

// Network callbacks and UI mutations are serialized on the main queue.
final class Match: ObservableObject {
    enum Mode { case lobby, local, hosting, browsing, connecting, online }
    static let service = "_gridduel._tcp"
    static func parameters() -> NWParameters {
        let params = NWParameters.tcp
        params.includePeerToPeer = true
        return params
    }
    let room = "Table " + String(Int.random(in: 1000...9999))
    @Published var mode = Mode.lobby
    @Published var board = Board()
    @Published var tables: [NWEndpoint] = []
    @Published var note = ""
    @Published var round = 1
    @Published var scores = [0,0]
    @Published var ready = false
    @Published var otherReady = false
    @Published var hostingReady = false
    private var host = false
    private var listener: NWListener?
    private var browser: NWBrowser?
    private var link: NWConnection?
    private var buffer = Data()

    // AI (Grok-trained ttt_weights.json). These settings never change the network protocol.
    @Published var weights: TTTWeights?
    @Published var weightsURL: URL?
    @Published var weightsStatus = "No weights loaded"
    @Published var weightsError = ""
    @Published var aiMe = false { didSet { aiSettingsChanged() } }        // online: my player is the AI
    @Published var aiX = false { didSet { aiSettingsChanged() } }         // local: X is the AI
    @Published var aiO = false { didSet { aiSettingsChanged() } }         // local: O is the AI
    @Published var autoRematch = false { didSet { aiSettingsChanged() } }
    @Published var lastAIMove: Int?
    @Published var aiThinking = false
    let aiDelay = 0.25
    let rematchDelay = 1.0
    private var aiGeneration = 0
    var myMark: String { host == !round.isMultiple(of: 2) ? "X" : "O" }
    var canPlay: Bool { !board.over && (mode == .local || (mode == .online && board.next == myMark)) }
    /// True when the side to move is played by the AI on this Mac.
    var aiTurn: Bool {
        guard active, !board.over, weights != nil else { return false }
        if mode == .local { return board.next == "X" ? aiX : aiO }
        return mode == .online && aiMe && board.next == myMark
    }
    /// True when a human on this Mac may click a square.
    var humanCanPlay: Bool { canPlay && !aiTurn }
    var aiActiveHere: Bool { mode == .local ? (aiX || aiO) : (mode == .online && aiMe) }
    func isAI(_ mark: String) -> Bool {
        if mode == .local { return mark == "X" ? aiX : aiO }
        return mode == .online && aiMe && mark == myMark
    }
    var active: Bool { mode == .local || mode == .online }
    var status: String {
        guard active else { return "Tic-Tac-Toe" }
        if let w = board.winner { return mode == .local ? "\(w) wins!" : (w == myMark ? "You win!" : "Opponent wins") }
        if board.over { return "It’s a draw" }
        if mode == .local { return "\(board.next)’s turn" }
        return canPlay ? "Your turn" : "Opponent’s turn"
    }
    // MARK: Weights loading (runtime, no recompile)
    func autoLoadWeights() {
        for url in TTTWeights.candidateURLs() where FileManager.default.fileExists(atPath: url.path) {
            if loadWeights(url) { return }
        }
        if weights == nil && weightsError.isEmpty { weightsStatus = "No ttt_weights.json found — use Load Weights (.json)" }
    }
    @discardableResult func loadWeights(_ url: URL) -> Bool {
        do {
            let w = try TTTWeights.load(url)
            weights = w; weightsURL = url; weightsError = ""
            weightsStatus = "\(w.fileName)" + (w.gamesTrained.map { " · \($0) games trained" } ?? "")
            log.notice("Loaded weights \(url.path, privacy: .public)")
            aiSettingsChanged()
            return true
        } catch {
            weightsError = "Couldn’t load \(url.lastPathComponent): \(error.localizedDescription)"
            if weights == nil { weightsStatus = "No weights loaded" }
            return false
        }
    }
    /// Re-reads the current weights file (e.g. after ttt_wargames auto-saved newer weights).
    func reloadWeights() {
        if let url = weightsURL { loadWeights(url) } else { autoLoadWeights() }
    }

    // MARK: AI scheduling
    private func aiSettingsChanged() { lastAIMove = nil; scheduleAI() }
    func scheduleAI() {
        aiGeneration += 1
        let gen = aiGeneration
        aiThinking = false
        guard weights != nil, active else { return }
        if board.over {
            guard autoRematch, !ready else { return }
            let mine = mode == .local ? (aiX || aiO) : aiMe
            guard mine else { return }
            DispatchQueue.main.asyncAfter(deadline: .now() + rematchDelay) { [weak self] in
                guard let self, gen == self.aiGeneration, self.board.over, !self.ready else { return }
                self.again()
            }
            return
        }
        guard aiTurn else { return }
        aiThinking = true
        let r = round, count = board.count
        DispatchQueue.main.asyncAfter(deadline: .now() + aiDelay) { [weak self] in
            guard let self, gen == self.aiGeneration else { return }
            self.aiThinking = false
            guard self.round == r, self.board.count == count, self.aiTurn, self.canPlay, let w = self.weights else { return }
            guard let i = w.bestMove(self.board.cells, mark: self.board.next) else { return }
            self.lastAIMove = i
            self.move(i)
        }
    }

    func leave(_ message: String = "") {
        listener?.cancel(); listener = nil
        browser?.cancel(); browser = nil
        link?.cancel(); link = nil
        buffer.removeAll()
        mode = .lobby; tables = []; note = message
        round = 1; scores = [0,0]; hostingReady = false
        lastAIMove = nil
        resetBoard()
    }
    func local() { leave(); mode = .local; scheduleAI() }
    func openTable() {
        leave(); host = true; mode = .hosting
        do {
            let server = try NWListener(using: Self.parameters())
            listener = server
            server.service = .init(name: room, type: Self.service)
            server.stateUpdateHandler = { [weak self, weak server] state in
                guard let self, let server, self.listener === server else { return }
                log.notice("Listener: \(String(describing: state), privacy: .public)")
                switch state {
                case .ready: self.hostingReady = true; self.note = ""
                case .waiting: self.note = "Check Local Network access and Wi-Fi."
                case .failed: self.leave("Couldn’t host. Check Local Network access.")
                default: break
                }
            }
            server.newConnectionHandler = { [weak self, weak server] connection in
                guard let self, let server, self.listener === server, self.link == nil else { connection.cancel(); return }
                self.connect(connection)
            }
            server.start(queue: .main)
        } catch { leave("Couldn’t open a table.") }
    }
    func browse() {
        leave(); host = false; mode = .browsing
        let finder = NWBrowser(for: .bonjour(type: Self.service, domain: "local."), using: Self.parameters())
        browser = finder
        finder.stateUpdateHandler = { [weak self, weak finder] state in
            guard let self, let finder, self.browser === finder else { return }
            log.notice("Browser: \(String(describing: state), privacy: .public)")
            switch state {
            case .waiting: self.note = "Check Local Network access and Wi-Fi."
            case .ready: self.note = ""
            case .failed: self.leave("Discovery failed. Check Local Network access.")
            default: break
            }
        }
        finder.browseResultsChangedHandler = { [weak self, weak finder] results, _ in
            guard let self, let finder, self.browser === finder else { return }
            log.notice("Nearby results: \(results.count)")
            self.tables = results.map(\.endpoint).sorted { $0.tableName < $1.tableName }
        }
        finder.start(queue: .main)
    }
    func join(_ endpoint: NWEndpoint) {
        guard mode == .browsing else { return }
        browser?.cancel(); browser = nil
        connect(NWConnection(to: endpoint, using: Self.parameters()))
    }
    private func connect(_ c: NWConnection) {
        mode = .connecting; note = ""; link = c
        c.stateUpdateHandler = { [weak self, weak c] state in
            guard let self, let c, self.link === c else { return }
            log.notice("TCP: \(String(describing: state), privacy: .public)")
            switch state {
            case .waiting(let reason): self.note = "Waiting for a route (\(reason))."
            case .ready:
                self.note = ""
                self.send(Packet("gridduel/1"))
                self.receive(c)
            case .failed, .cancelled: self.leave("Connection lost. Start a new game.")
            default: break
            }
        }
        c.start(queue: .main)
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) { [weak self, weak c] in
            guard let self, let c, self.link === c, self.mode == .connecting else { return }
            self.leave("Connection timed out. Try again.")
        }
    }
    private func send(_ p: Packet) {
        guard let c = link, var data = try? JSONEncoder().encode(p) else { return }
        data.append(10)
        c.send(content: data, completion: .contentProcessed { [weak self, weak c] error in
            if let self, let c, self.link === c, error != nil { self.leave("Connection lost.") }
        })
    }
    private func receive(_ c: NWConnection) {
        c.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self, weak c] data, _, end, error in
            guard let self, let c, self.link === c else { return }
            if let data { self.buffer.append(data) }
            while let i = self.buffer.firstIndex(of: 10) {
                let frame = self.buffer.prefix(upTo: i)
                guard frame.count <= 512, let packet = try? JSONDecoder().decode(Packet.self, from: frame),
                      self.accept(packet) else { self.leave("Incompatible game data. Please reconnect."); return }
                self.buffer.removeSubrange(...i)
            }
            if end || error != nil || self.buffer.count > 512 { self.leave("The other player disconnected."); return }
            self.receive(c)
        }
    }
    private func accept(_ p: Packet) -> Bool {
        if mode == .connecting && p.type == "gridduel/1" {
            listener?.cancel(); listener = nil
            log.notice("Game handshake complete")
            mode = .online
            scheduleAI()
            return true
        }
        guard mode == .online, p.round == round else { return false }
        if p.type == "move", board.next != myMark, board.play(p.value) { score(); scheduleAI(); return true }
        if p.type == "again", board.over, !otherReady { otherReady = true; advance(); return true }
        return false
    }
    func move(_ index: Int) {
        guard canPlay, board.play(index) else { return }
        score()
        if mode == .online { send(Packet("move", round, index)) }
        scheduleAI()
    }
    private func score() {
        if let w = board.winner { scores[w == (mode == .local ? "X" : myMark) ? 0 : 1] += 1 }
    }
    func again() {
        guard active, board.over, !ready else { return }
        ready = true
        if mode == .online { send(Packet("again", round)) }
        advance()
        scheduleAI()
    }
    private func advance() {
        if ready && (otherReady || mode == .local) { round += 1; resetBoard(); lastAIMove = nil; scheduleAI() }
    }
    private func resetBoard() { board = Board(); ready = false; otherReady = false; aiGeneration += 1 }
}
// MARK: - Grok-trained neural network AI (ttt_weights.json from ttt_wargames)

struct AIModelError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

/// One afterstate value network: 9 inputs -> hidden ReLU -> 1 linear output.
struct TTTNet {
    let hidden: Int
    let w1: [[Double]]   // hidden x 9
    let b1: [Double]     // hidden
    let w2: [Double]     // hidden
    let b2: Double

    func value(_ x: [Double]) -> Double {
        var out = b2
        for j in 0..<hidden {
            var z = b1[j]
            for i in 0..<9 { z += w1[j][i] * x[i] }
            if z > 0 { out += w2[j] * z }
        }
        return out
    }

    private static func numbers(_ v: Any?, _ name: String) throws -> [Double] {
        guard let arr = v as? [Any] else { throw AIModelError(message: "\(name) is missing or not an array") }
        return try arr.map {
            guard let n = $0 as? NSNumber else { throw AIModelError(message: "\(name) contains a non-number") }
            return n.doubleValue
        }
    }

    /// Accepts w1 as 40x9 nested rows or a flat 360 list (row-major),
    /// w2 as 40 floats or [[40 floats]] / [[1],[1],...], b2 as a scalar or [scalar].
    static func parse(_ obj: Any?, _ name: String) throws -> TTTNet {
        guard let d = obj as? [String: Any] else { throw AIModelError(message: "\(name) is missing") }
        var w1: [[Double]] = []
        if let rows = d["w1"] as? [Any], let first = rows.first {
            if first is [Any] {
                for r in rows { w1.append(try numbers(r, "\(name).w1 row")) }
            } else {
                let flat = try numbers(rows, "\(name).w1")
                guard flat.count % 9 == 0 else { throw AIModelError(message: "\(name).w1 flat length \(flat.count) is not a multiple of 9") }
                for j in stride(from: 0, to: flat.count, by: 9) { w1.append(Array(flat[j..<j+9])) }
            }
        } else { throw AIModelError(message: "\(name).w1 is missing") }
        let hidden = w1.count
        guard hidden > 0, w1.allSatisfy({ $0.count == 9 }) else { throw AIModelError(message: "\(name).w1 must be hidden x 9") }
        let b1 = try numbers(d["b1"], "\(name).b1")
        guard b1.count == hidden else { throw AIModelError(message: "\(name).b1 has \(b1.count) values, expected \(hidden)") }
        var w2: [Double]
        if let rows = d["w2"] as? [Any], let first = rows.first, first is [Any] {
            let nested = try rows.map { try numbers($0, "\(name).w2 row") }
            if nested.count == 1 { w2 = nested[0] } else { w2 = nested.flatMap { $0 } }
        } else { w2 = try numbers(d["w2"], "\(name).w2") }
        guard w2.count == hidden else { throw AIModelError(message: "\(name).w2 has \(w2.count) values, expected \(hidden)") }
        let b2: Double
        if let n = d["b2"] as? NSNumber { b2 = n.doubleValue }
        else if let arr = d["b2"] as? [Any], let n = arr.first as? NSNumber { b2 = n.doubleValue }
        else { throw AIModelError(message: "\(name).b2 is missing") }
        return TTTNet(hidden: hidden, w1: w1, b1: b1, w2: w2, b2: b2)
    }
}

/// A loaded ttt_weights.json: separate networks for X and O.
struct TTTWeights {
    let netX: TTTNet
    let netO: TTTNet
    let gamesTrained: Int?
    let url: URL
    var fileName: String { url.lastPathComponent }

    static func load(_ url: URL) throws -> TTTWeights {
        let data: Data
        do { data = try Data(contentsOf: url) } catch { throw AIModelError(message: "Can’t read \(url.lastPathComponent): \(error.localizedDescription)") }
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw AIModelError(message: "\(url.lastPathComponent) is not a JSON object")
        }
        let netX = try TTTNet.parse(root["net_x"], "net_x")
        let netO = try TTTNet.parse(root["net_o"], "net_o")
        let games = (root["games_trained"] as? NSNumber)?.intValue
        return TTTWeights(netX: netX, netO: netO, gamesTrained: games, url: url)
    }

    /// Places to look for ttt_weights.json at launch, in order.
    static func candidateURLs() -> [URL] {
        var urls = [Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("ttt_weights.json")]
        urls.append(FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Desktop/TTT/TTT/ttt_weights.json"))
        urls.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("ttt_weights.json"))
        return urls
    }

    /// Cells use the Board encoding: "" empty, "X", "O". mark is "X" or "O".
    static func winner(_ cells: [String]) -> String? {
        for l in Board.lines where !cells[l[0]].isEmpty && cells[l[0]] == cells[l[1]] && cells[l[1]] == cells[l[2]] { return cells[l[0]] }
        return nil
    }

    /// Value of the board after mark has just moved there.
    func afterValue(_ cells: [String], mark: String) -> Double {
        if let w = Self.winner(cells) { return w == mark ? 1.0 : -1.0 }
        if !cells.contains("") { return 0.0 }
        let x = cells.map { $0.isEmpty ? 0.0 : ($0 == mark ? 1.0 : -1.0) }
        return (mark == "X" ? netX : netO).value(x)
    }

    /// Greedy afterstate move: highest score, ties go to the lowest index.
    func bestMove(_ cells: [String], mark: String) -> Int? {
        var best: Int? = nil
        var bestScore = -Double.infinity
        for i in 0..<9 where cells[i].isEmpty {
            var b = cells
            b[i] = mark
            let v = afterValue(b, mark: mark)
            if best == nil || v > bestScore { best = i; bestScore = v }
        }
        return best
    }

    func scores(_ cells: [String], mark: String) -> [Double?] {
        (0..<9).map { i -> Double? in
            guard cells[i].isEmpty else { return nil }
            var b = cells; b[i] = mark
            return afterValue(b, mark: mark)
        }
    }
}

extension NWEndpoint {
    var tableName: String {
        if case .service(let name, _, _, _) = self { return name }
        return "Nearby table"
    }
}
