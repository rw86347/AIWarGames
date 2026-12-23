import Foundation
import Network

@main struct Tests {
    static let a = Match(), b = Match()
    static var step = 0

    // MARK: - AI tests
    static let weightsPath = "/Users/rwilson/Desktop/TTT/TTT/ttt_weights.json"
    static let c = Match(), d = Match()
    static var aiRoundsDone = 0
    static var aiMovesSeen = 0

    static func cells(_ s: String) -> [String] { s.map { $0 == "." ? "" : String($0) } }

    /// Minimax outcome for the player to move with optimal play: 1 win, 0 draw, -1 loss (from mover's view... returned as X perspective)
    static func mm(_ b: [String], _ turn: String) -> Int {
        if let w = TTTWeights.winner(b) { return w == "X" ? 1 : -1 }
        if !b.contains("") { return 0 }
        var best = turn == "X" ? -2 : 2
        for i in 0..<9 where b[i].isEmpty {
            var n = b; n[i] = turn
            let v = mm(n, turn == "X" ? "O" : "X")
            best = turn == "X" ? max(best, v) : min(best, v)
        }
        return best
    }

    static func aiTests() {
        // 1. Load weights
        let m = Match()
        precondition(m.loadWeights(URL(fileURLWithPath: weightsPath)), m.weightsError)
        guard let w = m.weights else { preconditionFailure("no weights") }
        precondition((w.gamesTrained ?? 0) > 0)
        print("Loaded \(w.fileName): games_trained = \(w.gamesTrained ?? -1), status: \(m.weightsStatus)")
        m.autoLoadWeights()
        precondition(m.weights != nil)

        // Alternate JSON layouts: flat w1, w2 as [[...]], b2 as [scalar] must give identical nets
        let raw = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: weightsPath))) as! [String: Any]
        var alt = raw
        for key in ["net_x", "net_o"] {
            var n = raw[key] as! [String: Any]
            n["w1"] = (n["w1"] as! [[Double]]).flatMap { $0 }
            n["w2"] = [n["w2"] as! [Double]]
            n["b2"] = [n["b2"] as! Double]
            alt[key] = n
        }
        let altURL = FileManager.default.temporaryDirectory.appendingPathComponent("ttt_weights_alt_layout.json")
        try! JSONSerialization.data(withJSONObject: alt).write(to: altURL)
        let altW = try! TTTWeights.load(altURL)
        try? FileManager.default.removeItem(at: altURL)
        let badURL = FileManager.default.temporaryDirectory.appendingPathComponent("ttt_weights_bad.json")
        try! "{\"net_x\": {}}".write(to: badURL, atomically: true, encoding: .utf8)
        let bm = Match()
        precondition(!bm.loadWeights(badURL) && !bm.weightsError.isEmpty && bm.weights == nil)
        try? FileManager.default.removeItem(at: badURL)
        print("Alternate JSON layouts accepted; bad file reports an error: ok")

        // 2a. Parity with the Python reference (ttt_wargames.c rules) on every reachable position
        var checked = 0
        if let ref = try? String(contentsOfFile: "parity_ref.txt", encoding: .utf8) {
            for line in ref.split(separator: "\n") {
                let chars = Array(line)
                let b = cells(String(chars[0..<9])), mark = String(chars[9]), expected = Int(String(chars[10]))!
                let got = w.bestMove(b, mark: mark)!
                precondition(got == expected, "parity mismatch \(line): got \(got)")
                precondition(altW.bestMove(b, mark: mark)! == expected)
                checked += 1
            }
            print("AI parity with Python/C reference: \(checked) reachable positions, all identical")
        } else { print("parity_ref.txt not found; skipped full parity") }

        // 2b. Sample positions
        precondition(w.bestMove(cells("........."), mark: "X") != nil)
        // X can win at 2
        precondition(w.bestMove(cells("XX.OO...."), mark: "X") == 2, "X should take the win")
        // O must block X at 2
        precondition(w.bestMove(cells("XX..O...."), mark: "O") == 2, "O should block")
        // O can win at 5 instead of blocking? O to move, O has 3,4 -> win at 5
        precondition(w.bestMove(cells("XX.OO...."), mark: "O") == 5, "O should take its own win")
        print("Sample positions: empty board X -> \(w.bestMove(cells("........."), mark: "X")!), win/block checks passed")

        // 2c. Never loses from the empty board against ANY opponent play, as X and as O; count minimax-optimal moves
        var losses = 0, games = 0
        func explore(_ b: [String], _ turn: String, _ ai: String) {
            if TTTWeights.winner(b) != nil || !b.contains("") {
                games += 1
                if let win = TTTWeights.winner(b), win != ai { losses += 1 }
                return
            }
            if turn == ai {
                var n = b; n[w.bestMove(b, mark: ai)!] = ai
                explore(n, ai == "X" ? "O" : "X", ai)
            } else {
                for i in 0..<9 where b[i].isEmpty { var n = b; n[i] = turn; explore(n, ai, ai) }
            }
        }
        explore(cells("........."), "X", "X")
        let xGames = games, xLosses = losses
        games = 0; losses = 0
        explore(cells("........."), "X", "O")
        precondition(xLosses == 0 && losses == 0, "AI lost: X \(xLosses), O \(losses)")
        print("Never loses from empty board vs every opponent play: as X \(xGames) games/\(xLosses) losses, as O \(games) games/\(losses) losses")

        var positions = 0, optimal = 0
        func walk(_ b: [String], _ turn: String, _ seen: inout Set<String>) {
            let key = b.map { $0.isEmpty ? "." : $0 }.joined() + turn
            if seen.contains(key) { return }
            seen.insert(key)
            if TTTWeights.winner(b) != nil || !b.contains("") { return }
            let mv = w.bestMove(b, mark: turn)!
            precondition(b[mv].isEmpty)
            var n = b; n[mv] = turn
            let best = mm(b, turn), after = mm(n, turn == "X" ? "O" : "X")
            positions += 1
            if best == after { optimal += 1 }
            for i in 0..<9 where b[i].isEmpty { var k = b; k[i] = turn; walk(k, turn == "X" ? "O" : "X", &seen) }
        }
        var seen = Set<String>()
        walk(cells("........."), "X", &seen)
        precondition(positions == 4520, "expected 4520 reachable positions, walked \(positions)")
        print("Minimax check: AI move is optimal in \(optimal)/\(positions) reachable positions")

        // Reload picks up a changed file
        m.reloadWeights()
        precondition(m.weights != nil && m.weightsError.isEmpty)
    }
    static func main() {
        precondition(Match.parameters().includePeerToPeer)
        for line in Board.lines {
            var board = Board()
            let rest = (0...8).filter { !line.contains($0) }
            for i in [line[0],rest[0],line[1],rest[1],line[2]] { precondition(board.play(i)) }
            precondition(board.winner == "X" && !board.play(rest[2]))
        }
        a.local()
        for i in [-1,9,0,0,1,2,4,3,5,7,6,8] { a.move(i) }
        precondition(a.board.over && a.board.winner == nil && a.scores == [0,0])
        print("Rules passed")
        aiTests()
        a.openTable(); b.browse()
        DispatchQueue.main.asyncAfter(deadline: .now()+60) {
            print("Timeout",step,a.mode,a.note,b.mode,b.note); exit(1)
        }
        tick()
        dispatchMain()
    }
    static func tick() {
        switch step {
        case 0:
            if let table = b.tables.first(where: { $0.tableName == a.room }) {
                print("Found",table); b.join(table); step = 1
            }
        case 1...5:
            if a.mode == .online && b.mode == .online && a.board.count == step-1 && b.board.count == step-1 {
                let player = step % 2 == 1 ? a : b
                player.move([0,3,1,4,2][step-1]); player.move(8)
                step += 1
            }
        case 6:
            if b.board.over {
                precondition(a.scores == [1,0] && b.scores == [0,1])
                a.again(); b.again(); step += 1
            }
        case 7:
            if a.round == 2 && b.round == 2 { precondition(b.canPlay && !a.canPlay); b.move(4); step += 1 }
        case 8:
            if a.board.cells[4] == "X" { b.leave(); step = 9 }
        case 9:
            if a.mode == .lobby { print("Network game, rematch and disconnect passed"); step = 10; startAIMatch() }
        default: break
        }
        aiTick()
        DispatchQueue.main.asyncAfter(deadline: .now()+0.05) { tick() }
    }
    // 3. AI vs AI over local Bonjour _gridduel._tcp between two Match instances, with auto-rematch
    static func startAIMatch() {
        c.autoLoadWeights(); d.autoLoadWeights()
        precondition(c.weights != nil && d.weights != nil, "AI peers need weights: \(c.weightsStatus) / \(d.weightsStatus)")
        c.aiMe = true; d.aiMe = true
        c.autoRematch = true; d.autoRematch = true
        c.openTable(); d.browse()
        DispatchQueue.main.asyncAfter(deadline: .now()+40) {
            print("AI Timeout", step, c.mode, c.note, d.mode, d.note, c.round, d.round); exit(1)
        }
    }
    static var lastCount = 0
    static func aiTick() {
        switch step {
        case 10:
            if let table = d.tables.first(where: { $0.tableName == c.room }) {
                print("AI peer found", table); d.join(table); step = 11
            }
        case 11:
            if c.mode == .online && d.mode == .online { step = 12 }
            fallthrough
        case 12:
            if c.board.count != lastCount { lastCount = c.board.count; aiMovesSeen += 1 }
            if c.board.count == d.board.count { precondition(c.board.cells == d.board.cells, "boards diverged") }
            if c.round >= 4 && d.round >= 4 {
                print("AI vs AI over Bonjour: \(c.round - 1) rounds auto-played and auto-rematched; host scores \(c.scores), guest scores \(d.scores)")
                precondition(c.scores[0] == d.scores[1] && c.scores[1] == d.scores[0])
                precondition(c.scores[0] + c.scores[1] <= c.round - 1)
                d.leave(); step = 13
            }
        case 13:
            if c.mode == .lobby { print("AI Bonjour match ended cleanly after disconnect"); print("All tests passed"); exit(0) }
        default: break
        }
    }
}
