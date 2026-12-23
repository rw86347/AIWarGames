import Foundation

func assertTrue(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
}

func test1RulesBridge() {
    print("[1/5] Testing unmodified chess_rules + chessduel/1 protocol bridge...")
    var state = ChessState()
    let legal = state.legalUCIs()
    assertTrue(legal.count == 20, "Expected 20 opening moves, got \(legal.count)")
    assertTrue(state.fen.hasPrefix("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"), "Unexpected start FEN: \(state.fen)")

    // Scholar's mate: 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#
    for uci in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"] {
        assertTrue(state.apply(uci: uci), "Move \(uci) should be legal")
    }
    assertTrue(state.status == .checkmate, "Expected checkmate, got \(state.status)")
    assertTrue(state.resultString == "1-0", "Expected 1-0, got \(state.resultString)")
    assertTrue(state.inCheck(.black), "Black king should be in check")

    // Protocol wire encode/decode round-trip
    let moveFrame = ChessDuelWire.Message.move(gameId: "t-1", ply: 7, uci: "h5f7", fen: state.fen)
    guard let encoded = ChessDuelWire.encode(moveFrame),
          let decoded = ChessDuelWire.decode(encoded),
          case let .move(gid, ply, uci, fen) = decoded else {
        assertTrue(false, "Wire encode/decode failed")
        return
    }
    assertTrue(gid == "t-1" && ply == 7 && uci == "h5f7", "Decoded move fields mismatch")
    assertTrue(ChessDuelWire.fenCoreEqual(fen, state.fen), "FEN core equality failed")
    print("  PASS: 20 opening moves, Scholar's Mate checkmate, chessduel/1 wire round-trip.")
}

func test2WeightsLoad() -> ChessWeights? {
    print("[2/5] Testing chess_weights.json load and legal move inference...")
    let path = "/Users/rwilson/Desktop/TTT/Chess/chess_weights.json"
    guard FileManager.default.fileExists(atPath: path) else {
        print("  SKIP: chess_weights.json not present at \(path)")
        return nil
    }
    do {
        let model = try ChessWeights(path: path)
        assertTrue(model.gamesTrained >= 0, "Invalid gamesTrained")
        var state = ChessState()
        guard let wMove = model.chooseMove(for: state) else {
            assertTrue(false, "White AI returned nil move")
            return nil
        }
        assertTrue(state.apply(uci: wMove), "White AI chose illegal move \(wMove)")
        guard let bMove = model.chooseMove(for: state) else {
            assertTrue(false, "Black AI returned nil move")
            return nil
        }
        assertTrue(state.apply(uci: bMove), "Black AI chose illegal move \(bMove)")
        print("  PASS: Loaded \(model.fileName) (\(model.gamesTrained) games trained); chose legal moves \(wMove), \(bMove).")
        return model
    } catch {
        assertTrue(false, "Failed loading weights: \(error)")
        return nil
    }
}

func test3QRRoundTrip() {
    print("[3/5] Testing CIQRCodeGenerator + Vision VNDetectBarcodesRequest round-trip...")
    let samplePayload = #"{"share":"contact","v":1,"contact":{"name":"ChessDuelTest","md5":"0123456789abcdef0123456789abcdef","pub":"MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAtestpayload0123456789"}}"#
    let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("chessduel_qr_test_\(UUID().uuidString).png")
    defer { try? FileManager.default.removeItem(at: tmpURL) }

    do {
        try QRHelper.savePNG(from: samplePayload, to: tmpURL, size: 512)
        guard let decoded = QRHelper.decode(url: tmpURL) else {
            assertTrue(false, "Vision failed to decode generated QR PNG")
            return
        }
        assertTrue(decoded == samplePayload, "QR round-trip payload mismatch")
        let summary = QRHelper.parseContactQR(decoded)
        assertTrue(summary?.name == "ChessDuelTest", "Contact QR name mismatch")
        print("  PASS: Generated 512px QR PNG and decoded exact payload via Vision.")
    } catch {
        assertTrue(false, "QR save failed: \(error)")
    }
}

func test4BonjourAIMatch(weights: ChessWeights?) {
    print("[4/5] Testing Local Bonjour (_chessduel._tcp) 2-peer automated AI match...")
    let suffix = String(UUID().uuidString.prefix(6))
    let host = BonjourChessTransport(localName: "CDTestHost-\(suffix)")
    let guest = BonjourChessTransport(localName: "CDTestGuest-\(suffix)")

    var hostBoard = ChessState()
    var guestBoard = ChessState()
    let targetPlies = 10
    var finished = false
    var challengeSent = false
    let gameId = "bj-test-\(suffix)"

    func chooseMove(_ state: ChessState) -> String {
        if let w = weights, let m = w.chooseMove(for: state) { return m }
        return state.legalUCIs().first!
    }

    host.onPeersChanged = { peers in
        guard !challengeSent, let p = peers.first(where: { $0.name == guest.localName }) else { return }
        challengeSent = true
        host.connect(to: p) {
            host.send(.challenge(gameId: gameId, hostColor: "white", fen: hostBoard.fen, timeControl: "none"))
        }
    }

    guest.onMessage = { msg in
        switch msg {
        case let .challenge(gid, _, _, _):
            guest.send(.accept(gameId: gid, white: "host", black: "guest"))
        case let .move(gid, _, uci, remoteFen):
            assertTrue(guestBoard.apply(uci: uci), "Guest failed applying host move \(uci)")
            assertTrue(ChessDuelWire.fenCoreEqual(guestBoard.fen, remoteFen), "Guest FEN desync")
            if guestBoard.ply >= targetPlies || guestBoard.status != .ongoing {
                finished = true
                return
            }
            let reply = chooseMove(guestBoard)
            assertTrue(guestBoard.apply(uci: reply), "Guest illegal reply")
            guest.send(.move(gameId: gid, ply: guestBoard.ply, uci: reply, fen: guestBoard.fen))
            if guestBoard.ply >= targetPlies || guestBoard.status != .ongoing {
                finished = true
            }
        default:
            break
        }
    }

    host.onMessage = { msg in
        switch msg {
        case let .accept(gid, _, _):
            let first = chooseMove(hostBoard)
            assertTrue(hostBoard.apply(uci: first), "Host illegal opening move")
            host.send(.move(gameId: gid, ply: hostBoard.ply, uci: first, fen: hostBoard.fen))
        case let .move(gid, _, uci, remoteFen):
            assertTrue(hostBoard.apply(uci: uci), "Host failed applying guest move \(uci)")
            assertTrue(ChessDuelWire.fenCoreEqual(hostBoard.fen, remoteFen), "Host FEN desync")
            if hostBoard.ply >= targetPlies || hostBoard.status != .ongoing {
                finished = true
                return
            }
            let reply = chooseMove(hostBoard)
            assertTrue(hostBoard.apply(uci: reply), "Host illegal reply")
            host.send(.move(gameId: gid, ply: hostBoard.ply, uci: reply, fen: hostBoard.fen))
            if hostBoard.ply >= targetPlies || hostBoard.status != .ongoing {
                finished = true
            }
        default:
            break
        }
    }

    guest.start()
    host.start()

    let deadline = Date().addingTimeInterval(20.0)
    while !finished && Date() < deadline {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }
    host.stop()
    guest.stop()

    assertTrue(finished, "Bonjour 2-peer AI match timed out (host ply=\(hostBoard.ply), guest ply=\(guestBoard.ply))")
    assertTrue(ChessDuelWire.fenCoreEqual(hostBoard.fen, guestBoard.fen), "Bonjour final FEN mismatch")
    print("  PASS: Bonjour 2-peer AI match completed \(hostBoard.ply) plies with identical FENs.")
}

func test5ShortMsgMatch(weights: ChessWeights?) {
    print("[5/5] Testing encrypted shortMessage match over mock_relay.py...")
    guard let relay = ProcessInfo.processInfo.environment["SHORTMSG_TEST_RELAY"], !relay.isEmpty else {
        assertTrue(false, "SHORTMSG_TEST_RELAY env var not set")
        return
    }

    let tmpRoot = FileManager.default.temporaryDirectory.appendingPathComponent("chessduel_sm_test_\(UUID().uuidString)")
    let dirA = tmpRoot.appendingPathComponent("alice").path
    let dirB = tmpRoot.appendingPathComponent("bob").path
    defer { try? FileManager.default.removeItem(at: tmpRoot) }

    let alice = ShortMsgChessTransport()
    let bob = ShortMsgChessTransport()

    var aliceMD5 = "", aliceQR = ""
    var bobMD5 = "", bobQR = ""
    var readyCount = 0

    alice.open(relayURL: relay, displayName: "AliceBot", identityDir: dirA) { res in
        if case let .success(info) = res { aliceMD5 = info.md5; aliceQR = info.qrJSON; readyCount += 1 }
        else { assertTrue(false, "Alice open failed: \(res)") }
    }
    bob.open(relayURL: relay, displayName: "BobBot", identityDir: dirB) { res in
        if case let .success(info) = res { bobMD5 = info.md5; bobQR = info.qrJSON; readyCount += 1 }
        else { assertTrue(false, "Bob open failed: \(res)") }
    }

    var deadline = Date().addingTimeInterval(25.0)
    while readyCount < 2 && Date() < deadline {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }
    assertTrue(readyCount == 2, "Timed out generating RSA-4096 identities")

    // Also verify real RSA-4096 Contact QR PNG + Vision round-trip!
    let qrPNG = tmpRoot.appendingPathComponent("alice_qr.png")
    try! QRHelper.savePNG(from: aliceQR, to: qrPNG, size: 640)
    let scannedAliceQR = QRHelper.decode(url: qrPNG)
    assertTrue(scannedAliceQR == aliceQR, "Real RSA-4096 Contact QR failed Vision round-trip!")

    var pairedCount = 0
    alice.addContactQR(bobQR) { res in
        if case .success = res { pairedCount += 1 }
        else { assertTrue(false, "Alice addContactQR failed") }
    }
    bob.addContactQR(scannedAliceQR!) { res in
        if case .success = res { pairedCount += 1 }
        else { assertTrue(false, "Bob addContactQR failed") }
    }
    deadline = Date().addingTimeInterval(10.0)
    while pairedCount < 2 && Date() < deadline {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }
    assertTrue(pairedCount == 2, "QR contact pairing timed out")

    var boardA = ChessState()
    var boardB = ChessState()
    let targetPlies = 8
    var done = false
    let gameId = "sm-test-001"

    func chooseMove(_ state: ChessState) -> String {
        if let w = weights, let m = w.chooseMove(for: state) { return m }
        return state.legalUCIs().first!
    }

    bob.onMessage = { sender, _, msg in
        switch msg {
        case let .challenge(gid, _, _, _):
            bob.send(.accept(gameId: gid, white: aliceMD5, black: bobMD5), toMD5: sender)
        case let .move(gid, _, uci, remoteFen):
            assertTrue(boardB.apply(uci: uci), "Bob illegal move \(uci)")
            assertTrue(ChessDuelWire.fenCoreEqual(boardB.fen, remoteFen), "Bob FEN desync")
            if boardB.ply >= targetPlies || boardB.status != .ongoing {
                bob.send(.resign(gameId: gid), toMD5: sender)
                done = true
                return
            }
            let reply = chooseMove(boardB)
            assertTrue(boardB.apply(uci: reply), "Bob illegal reply")
            bob.send(.move(gameId: gid, ply: boardB.ply, uci: reply, fen: boardB.fen), toMD5: sender)
        default:
            break
        }
    }

    alice.onMessage = { sender, _, msg in
        switch msg {
        case let .accept(gid, _, _):
            let m = chooseMove(boardA)
            assertTrue(boardA.apply(uci: m), "Alice illegal opening")
            alice.send(.move(gameId: gid, ply: boardA.ply, uci: m, fen: boardA.fen), toMD5: sender)
        case let .move(gid, _, uci, remoteFen):
            assertTrue(boardA.apply(uci: uci), "Alice illegal move \(uci)")
            assertTrue(ChessDuelWire.fenCoreEqual(boardA.fen, remoteFen), "Alice FEN desync")
            if boardA.ply >= targetPlies || boardA.status != .ongoing {
                done = true
                return
            }
            let reply = chooseMove(boardA)
            assertTrue(boardA.apply(uci: reply), "Alice illegal reply")
            alice.send(.move(gameId: gid, ply: boardA.ply, uci: reply, fen: boardA.fen), toMD5: sender)
        case .resign:
            done = true
        default:
            break
        }
    }

    alice.startPolling(waitSec: 0.25)
    bob.startPolling(waitSec: 0.25)
    alice.send(.challenge(gameId: gameId, hostColor: "white", fen: boardA.fen, timeControl: "none"), toMD5: bobMD5)

    deadline = Date().addingTimeInterval(30.0)
    while !done && Date() < deadline {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }

    alice.close()
    bob.close()

    assertTrue(done, "shortMSG encrypted match timed out (A ply=\(boardA.ply), B ply=\(boardB.ply))")
    assertTrue(ChessDuelWire.fenCoreEqual(boardA.fen, boardB.fen), "shortMSG final FEN mismatch")
    print("  PASS: Encrypted shortMSG match (with real RSA-4096 QR Vision round-trip) completed \(boardA.ply) plies with identical FENs.")
}

@main
struct ChessDuelTestRunner {
    static func main() {
        test1RulesBridge()
        let loadedWeights = test2WeightsLoad()
        test3QRRoundTrip()
        test4BonjourAIMatch(weights: loadedWeights)
        test5ShortMsgMatch(weights: loadedWeights)
        print("ALL 5 CHESS DUEL TESTS PASSED!")
    }
}

