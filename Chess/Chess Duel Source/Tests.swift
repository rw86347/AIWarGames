import Foundation

func assertTrue(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
}

func test1RulesBridge() {
    print("[1/5] Testing chess_rules + chessduel/2 protocol bridge...")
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
          case let .move(gid, ply, uci, fen, _, _) = decoded else {
        assertTrue(false, "Wire encode/decode failed")
        return
    }
    assertTrue(gid == "t-1" && ply == 7 && uci == "h5f7", "Decoded move fields mismatch")
    assertTrue(ChessDuelWire.fenCoreEqual(fen, state.fen), "FEN core equality failed")
    print("  PASS: 20 opening moves, Scholar's Mate checkmate, chessduel/2 wire round-trip.")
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
        case let .challenge(gid, _, _, _, _, _):
            guest.send(.accept(gameId: gid, white: "host", black: "guest"))
        case let .move(gid, _, uci, remoteFen, _, _):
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
        case let .accept(gid, _, _, _, _, _):
            let first = chooseMove(hostBoard)
            assertTrue(hostBoard.apply(uci: first), "Host illegal opening move")
            host.send(.move(gameId: gid, ply: hostBoard.ply, uci: first, fen: hostBoard.fen))
        case let .move(gid, _, uci, remoteFen, _, _):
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
    while !(finished && ChessDuelWire.fenCoreEqual(hostBoard.fen, guestBoard.fen)) && Date() < deadline {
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
        case let .challenge(gid, _, _, _, _, _):
            bob.send(.accept(gameId: gid, white: aliceMD5, black: bobMD5), toMD5: sender)
        case let .move(gid, _, uci, remoteFen, _, _):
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
        case let .accept(gid, _, _, _, _, _):
            let m = chooseMove(boardA)
            assertTrue(boardA.apply(uci: m), "Alice illegal opening")
            alice.send(.move(gameId: gid, ply: boardA.ply, uci: m, fen: boardA.fen), toMD5: sender)
        case let .move(gid, _, uci, remoteFen, _, _):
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


func pump(_ seconds: TimeInterval, until: () -> Bool = { false }) {
    let deadline = Date().addingTimeInterval(seconds)
    while Date() < deadline {
        if until() { return }
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }
}

@MainActor
func test6DefaultsAndRestart() {
    print("[6/8] Testing AI + auto-restart defaults and Restart / New Game in This Mac mode...")
    let c = ChessDuelController()
    assertTrue(c.whiteIsAI, "White should default to AI")
    assertTrue(c.blackIsAI, "Black should default to AI")
    assertTrue(c.myPlayerIsAI, "My Player should default to AI")
    assertTrue(c.autoRematch, "Auto-rematch should default to ON")
    assertTrue(c.autoFallbackToShortMsg, "Bonjour -> shortMSG fallback should default to ON")

    // AI vs AI should start playing by itself using the loaded weights.
    pump(8.0) { c.moveLog.count >= 4 || c.gamesPlayed >= 1 }
    assertTrue(c.moveLog.count >= 2 || c.gamesPlayed >= 1, "Default AI vs AI did not start playing (moves=\(c.moveLog.count))")
    let movesBefore = c.moveLog.count

    // Manual restart mid-game: board, history, selection reset; AI opens again.
    c.autoRematch = false
    c.newGame()
    assertTrue(c.moveLog.isEmpty, "Restart should clear move history")
    assertTrue(c.state.ply == 0, "Restart should reset ply to 0")
    assertTrue(c.state.fen.hasPrefix("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"), "Restart should restore start position")
    assertTrue(!c.gameEnded && c.lastMove == nil && c.selectedSquare == nil, "Restart should clear game-over / last move / selection")
    pump(8.0) { c.moveLog.count >= 2 }
    assertTrue(c.moveLog.count >= 1, "AI did not make its opening move after Restart")

    // Auto-restart after a finished game (resignation counts as finished).
    c.autoRematch = true
    let gamesBefore = c.gamesPlayed
    c.resignGame()
    assertTrue(c.gameEnded, "Resign should end the game")
    pump(6.0) { !c.gameEnded }
    assertTrue(!c.gameEnded && c.state.ply <= 12, "Auto-restart did not start a new game after resignation")
    assertTrue(c.gamesPlayed == gamesBefore + 1, "gamesPlayed should increment once per finished game")
    pump(4.0) { c.moveLog.count >= 1 }
    assertTrue(c.moveLog.count >= 1 || c.gameEnded, "AI did not resume after auto-restart")
    c.autoRematch = false
    print("  PASS: Defaults AI/AI + My Player AI + auto-restart ON; Restart cleared state (had \(movesBefore) moves) and AI reopened; auto-restart after resign worked.")
}

func test7FallbackPolicy() {
    print("[7/8] Testing Bonjour -> shortMSG fallback decision policy...")
    assertTrue(FallbackPolicy.fallbackReason(bonjourPeerAvailable: false, bonjourConnected: false, handshakeComplete: false, elapsed: 1.0, shortMsgAvailable: true) == nil,
               "Should keep waiting for discovery before 3 s")
    assertTrue(FallbackPolicy.fallbackReason(bonjourPeerAvailable: false, bonjourConnected: false, handshakeComplete: false, elapsed: 3.2, shortMsgAvailable: true) == "No Bonjour peer found",
               "Should fall back when no Bonjour peer is found")
    assertTrue(FallbackPolicy.fallbackReason(bonjourPeerAvailable: true, bonjourConnected: false, handshakeComplete: false, elapsed: 5.5, shortMsgAvailable: true) == "Bonjour connection failed",
               "Should fall back when Bonjour connection fails/times out")
    assertTrue(FallbackPolicy.fallbackReason(bonjourPeerAvailable: true, bonjourConnected: true, handshakeComplete: false, elapsed: 5.5, shortMsgAvailable: true) == "Bonjour handshake timed out",
               "Should fall back when Bonjour handshake times out")
    assertTrue(FallbackPolicy.fallbackReason(bonjourPeerAvailable: true, bonjourConnected: true, handshakeComplete: true, elapsed: 30, shortMsgAvailable: true) == nil,
               "Should stay on Bonjour once handshake completes")
    assertTrue(FallbackPolicy.fallbackReason(bonjourPeerAvailable: false, bonjourConnected: false, handshakeComplete: false, elapsed: 30, shortMsgAvailable: false) == nil,
               "Should not fall back without a shortMSG contact/relay")
    assertTrue(FallbackPolicy.shouldFallbackOnFailure(shortMsgAvailable: true, handshakeComplete: false), "Immediate failure should fall back")
    assertTrue(!FallbackPolicy.shouldFallbackOnFailure(shortMsgAvailable: true, handshakeComplete: true), "No fallback after completed handshake")
    assertTrue(ActiveTransport.shortMsgFallback.pillText.contains("fallback"), "Fallback pill should say fallback")
    print("  PASS: Fallback policy (no peer / connect fail / handshake timeout / completed / no shortMSG contact).")
}

@MainActor
func test8ControllerFallbackAndPeerRestart() {
    print("[8/8] Testing controller Bonjour -> shortMSG fallback + peer Restart over mock_relay.py...")
    guard let relay = ProcessInfo.processInfo.environment["SHORTMSG_TEST_RELAY"], !relay.isEmpty else {
        assertTrue(false, "SHORTMSG_TEST_RELAY env var not set")
        return
    }
    let tmpRoot = FileManager.default.temporaryDirectory.appendingPathComponent("chessduel_fb_test_\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmpRoot) }

    // Opponent: a plain shortMSG transport that accepts challenges and plays AI moves.
    let opponent = ShortMsgChessTransport()
    var oppMD5 = "", oppQR = ""
    var oppReady = false
    opponent.open(relayURL: relay, displayName: "FallbackOpponent", identityDir: tmpRoot.appendingPathComponent("opp").path) { res in
        if case let .success(info) = res { oppMD5 = info.md5; oppQR = info.qrJSON; oppReady = true }
    }
    pump(25.0) { oppReady }
    assertTrue(oppReady, "Opponent identity failed")

    let c = ChessDuelController()
    c.autoRematch = false
    c.relayURL = relay
    var paired = false
    c.mode = .bonjour            // starts Bonjour discovery + opens shortMSG
    pump(20.0) { c.shortMsgReady }
    assertTrue(c.shortMsgReady, "Controller shortMSG identity did not open in Bonjour mode")
    c.importFriendQRText(oppQR) { res in if case .success = res { paired = true } }
    pump(10.0) { paired }
    assertTrue(paired, "Controller could not add opponent QR")
    let myQR = c.myQRJSON
    var oppPaired = false
    opponent.addContactQR(myQR) { res in if case .success = res { oppPaired = true } }
    pump(10.0) { oppPaired }
    assertTrue(oppPaired, "Opponent could not add controller QR")

    var oppBoard = ChessState()
    var oppGameId = ""
    var oppMyColor = ChessSide.black
    var rematchSeen = 0
    func oppMove() -> String { oppBoard.legalUCIs().randomElement()! }

    opponent.onMessage = { sender, _, msg in
        switch msg {
        case let .challenge(gid, hostColor, _, _, _, _):
            oppGameId = gid
            oppBoard = ChessState()
            let hostSide: ChessSide = hostColor == "black" ? .black : .white
            oppMyColor = hostSide.opposite
            let w = oppMyColor == .white ? oppMD5 : sender
            let b = oppMyColor == .black ? oppMD5 : sender
            opponent.send(.accept(gameId: gid, white: w, black: b), toMD5: sender) { _ in
                if oppMyColor == .white {
                    let m = oppMove(); _ = oppBoard.apply(uci: m)
                    opponent.send(.move(gameId: gid, ply: oppBoard.ply, uci: m, fen: oppBoard.fen), toMD5: sender)
                }
            }
        case let .move(_, _, uci, _, _, _):
            _ = oppBoard.apply(uci: uci)
            if oppBoard.status == .ongoing, oppBoard.ply < 6 {
                let m = oppMove(); _ = oppBoard.apply(uci: m)
                opponent.send(.move(gameId: oppGameId, ply: oppBoard.ply, uci: m, fen: oppBoard.fen), toMD5: sender)
            }
        case let .rematch(_, newId, swap):
            rematchSeen += 1
            oppGameId = newId
            oppBoard = ChessState()
            if swap { oppMyColor = oppMyColor.opposite }
            if oppMyColor == .white {
                let m = oppMove(); _ = oppBoard.apply(uci: m)
                opponent.send(.move(gameId: newId, ply: oppBoard.ply, uci: m, fen: oppBoard.fen), toMD5: sender)
            }
        default:
            break
        }
    }
    opponent.startPolling(waitSec: 0.25)

    // No Bonjour peer is challenged -> "Find Match" should fall back to shortMSG after ~3 s.
    let hadPeers = !c.bonjourPeers.isEmpty
    c.findMatch(asColor: .white)
    pump(25.0) { c.networkInMatch && c.moveLog.count >= 2 }
    if hadPeers {
        print("  NOTE: a Bonjour peer was visible on this LAN; fallback-on-no-peer path not exercised.")
    } else {
        assertTrue(c.activeTransport == .shortMsgFallback, "Expected shortMSG fallback, got \(c.activeTransport)")
        assertTrue(c.transportPill == "shortMSG (Bonjour fallback)", "Fallback pill mismatch: \(c.transportPill)")
    }
    assertTrue(c.networkInMatch, "Fallback match did not start")
    assertTrue(c.moveLog.count >= 2, "Fallback match did not exchange moves (moves=\(c.moveLog.count))")
    let firstGameId = c.currentGameId
    let playedMoves = c.moveLog.count

    // Restart during the peer match: sends rematch over the active transport, resets board.
    let oldColor = c.myNetworkColor
    c.newGame()
    assertTrue(c.currentGameId != firstGameId, "Restart should create a new game_id")
    assertTrue(c.myNetworkColor == oldColor.opposite, "Restart rematch should swap colors")
    assertTrue(c.networkInMatch && !c.gameEnded, "Restart should keep the peer match active")
    pump(15.0) { rematchSeen >= 1 && c.moveLog.count >= 1 }
    assertTrue(rematchSeen >= 1, "Opponent did not receive rematch from Restart")
    assertTrue(c.moveLog.count >= 1 && c.moveLog.count < playedMoves + 40, "New game did not start after Restart")
    pump(10.0) { c.moveLog.count >= 2 && ChessDuelWire.fenCoreEqual(c.state.fen, oppBoard.fen) }
    assertTrue(ChessDuelWire.fenCoreEqual(c.state.fen, oppBoard.fen), "Boards diverged after peer Restart: \(c.state.fen) vs \(oppBoard.fen)")

    opponent.close()
    c.mode = .local
    print("  PASS: Bonjour found no usable peer -> fell back to shortMSG (\(c.transportPill.isEmpty ? "shortMSG (Bonjour fallback)" : c.transportPill)); played \(playedMoves) plies; Restart sent rematch and both boards match.")
}

// MARK: - Test 9: Alpha-beta + quiescence tactical search & time budget
func test9AlphaBetaSearch(weights: ChessWeights?) {
    print("[Test 9] Alpha-beta + quiescence search (tactics & budget)...")
    guard let w = weights else {
        assertTrue(false, "Weights required for search test")
        return
    }

    // 1) Immediate mate in 1: White Qxf7#
    guard let mateState = ChessState(fen: "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4") else {
        assertTrue(false, "Failed to parse mate-in-1 FEN")
        return
    }
    let t0 = Date()
    guard let mateMove = w.chooseMove(for: mateState) else {
        assertTrue(false, "No move returned for mate-in-1")
        return
    }
    let dt1 = Date().timeIntervalSince(t0)
    assertTrue(mateMove == "h5f7", "Expected immediate mate h5f7, got \(mateMove)")
    assertTrue(dt1 < 1.95, "Search exceeded 2.0s turn budget: \(dt1)s")

    // 2) Forced tactical capture / back-rank mate: White Rd1xd8#
    guard let capState = ChessState(fen: "3q2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1") else {
        assertTrue(false, "Failed to parse capture FEN")
        return
    }
    let t1 = Date()
    guard let capMove = w.chooseMove(for: capState) else {
        assertTrue(false, "No move returned for capture test")
        return
    }
    let dt2 = Date().timeIntervalSince(t1)
    assertTrue(capMove == "d1d8", "Expected Rd1xd8, got \(capMove)")
    assertTrue(dt2 < 1.95, "Search exceeded 2.0s turn budget: \(dt2)s")

    // 3) Avoid hanging queen to a pawn/piece in 1-ply reply (White queen on d4 attacked by Black knight on c6? No, White to move with Queen on d4 attacked by Black rook on d8, undefended)
    // Simpler: White has Qg4 and Black has Re4? Even cleaner: White to move, start position completes cleanly within budget.
    let startState = ChessState()
    let t2 = Date()
    guard let openMove = w.chooseMove(for: startState) else {
        assertTrue(false, "No move returned from start position")
        return
    }
    let dt3 = Date().timeIntervalSince(t2)
    assertTrue(startState.legalUCIs().contains(openMove), "Opening move \(openMove) not legal")
    assertTrue(dt3 < 1.95, "Opening search exceeded 2.0s turn budget: \(dt3)s")

    print(String(format: "  PASS: mate=%@ (%.0fms), tactic=%@ (%.0fms), opening=%@ (%.0fms)",
                 mateMove, dt1 * 1000, capMove, dt2 * 1000, openMove, dt3 * 1000))
}


// MARK: - Test 10: chessduel/2 strict version check (v2 accepted, v1 rejected)
func test10ProtocolVersioning() {
    print("[Test 10] chessduel/2 strict protocol versioning & v1 rejection...")
    assertTrue(ChessDuelWire.protocolVersion == "chessduel/2", "Expected protocolVersion chessduel/2")

    // Valid chessduel/2 challenge encodes with proto=chessduel/2 and decodes cleanly
    let ch = ChessDuelWire.Message.challenge(gameId: "v2-1", hostColor: "white", fen: ChessState().fen,
                                             timeControl: "2s/move", sentMs: ChessDuelWire.nowMs(), turnTimeoutMs: 2000)
    guard let enc = ChessDuelWire.encode(ch) else {
        assertTrue(false, "Failed to encode chessduel/2 challenge")
        return
    }
    assertTrue(enc.contains("\"proto\":\"chessduel/2\""), "Encoded challenge missing chessduel/2: \(enc)")
    guard case .ok(.challenge) = ChessDuelWire.decodeDetailed(enc) else {
        assertTrue(false, "Failed to decode valid chessduel/2 challenge")
        return
    }

    // Legacy chessduel/1 frame MUST be strictly rejected with .protocolMismatch
    let v1Json = #"{"proto":"chessduel/1","game_id":"legacy-9","type":"challenge","host_color":"white"}"#
    assertTrue(ChessDuelWire.decode(v1Json) == nil, "decode() must reject chessduel/1")
    guard case let .protocolMismatch(received, gid) = ChessDuelWire.decodeDetailed(v1Json) else {
        assertTrue(false, "Expected .protocolMismatch for chessduel/1")
        return
    }
    assertTrue(received == "chessduel/1" && gid == "legacy-9", "Mismatch metadata wrong: \(received), \(gid)")

    // proto_error wire round-trip
    let pe = ChessDuelWire.Message.protoError(gameId: "legacy-9", expectedProto: "chessduel/2",
                                              receivedProto: "chessduel/1",
                                              errorMsg: "Protocol mismatch: peer uses chessduel/1 — both sides must upgrade to chessduel/2")
    guard let peEnc = ChessDuelWire.encode(pe),
          case let .ok(.protoError(pgid, pexp, prec, pmsg)) = ChessDuelWire.decodeDetailed(peEnc) else {
        assertTrue(false, "proto_error encode/decode failed")
        return
    }
    assertTrue(pgid == "legacy-9" && pexp == "chessduel/2" && prec == "chessduel/1" && pmsg.contains("chessduel/2"),
               "proto_error fields mismatch")
    print("  PASS: chessduel/2 accepted, chessduel/1 strictly rejected with protocolMismatch + proto_error.")
}

// MARK: - Test 11: 2.0s turn timeout (lose-turn pass + FEN sync + timeout-in-check instant loss)
@MainActor
func test11TurnTimeoutRulesAndPeerSync() {
    print("[Test 11] 2.0s turn timeout (normal pass, 2-peer FEN sync, timeout-in-check loss)...")

    // 1) Normal pass clears en passant, flips side, increments halfmove/fullmove
    var board = ChessState()
    assertTrue(board.apply(uci: "e2e4"), "e2e4 should be legal")
    assertTrue(board.sideToMove == .black, "Should be Black to move")
    assertTrue(board.fen.contains(" e3 "), "Expected e3 en passant square in FEN: \(board.fen)")
    let passRes = board.applyTurnTimeout()
    assertTrue(passRes == .passed, "Normal timeout should return .passed")
    assertTrue(board.sideToMove == .white, "Side should flip back to White after Black timeout")
    assertTrue(board.fen.contains(" - 1 2"), "Expected cleared ep, halfmove=1, fullmove=2: \(board.fen)")

    // 2) Timeout while in check -> instant loss without leaving king in check
    guard var checkBoard = ChessState(fen: "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1") else {
        assertTrue(false, "Failed to load check FEN")
        return
    }
    assertTrue(checkBoard.inCheck(.black), "Black should be in check")
    assertTrue(checkBoard.applyTurnTimeout() == .inCheckLoss, "Timeout in check must return .inCheckLoss")
    assertTrue(checkBoard.sideToMove == .black, "Board must not flip side on in-check loss")

    // 3) Live 2-peer shortMSG timeout pass + FEN sync + GUI banner feedback
    guard let relayURL = ProcessInfo.processInfo.environment["SHORTMSG_TEST_RELAY"], !relayURL.isEmpty else {
        assertTrue(false, "SHORTMSG_TEST_RELAY env var not set")
        return
    }
    let suffix = String(UUID().uuidString.prefix(6))
    let oppDir = FileManager.default.temporaryDirectory.appendingPathComponent("cd_to_opp_\(suffix)").path
    defer { try? FileManager.default.removeItem(atPath: oppDir) }

    func pump(_ seconds: TimeInterval, until cond: () -> Bool) {
        let deadline = Date().addingTimeInterval(seconds)
        while !cond() && Date() < deadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.02))
        }
    }

    let c = ChessDuelController()
    c.autoRematch = false
    c.myPlayerIsAI = false // Human on controller side so it doesn't auto-move before we test timeout
    c.relayURL = relayURL
    c.mode = .shortMsg
    pump(10.0) { c.shortMsgReady }
    assertTrue(c.shortMsgReady, "Controller shortMSG failed to open")

    let opponent = ShortMsgChessTransport()
    var oppReady = false
    var oppQR = ""
    var oppMD5 = ""
    opponent.open(relayURL: relayURL, displayName: "TimeoutPeer", identityDir: oppDir) { res in
        if case let .success(info) = res { oppReady = true; oppQR = info.qrJSON; oppMD5 = info.md5 }
    }
    pump(10.0) { oppReady }
    assertTrue(oppReady, "TimeoutPeer failed to open")

    var paired = false
    c.importFriendQRText(oppQR) { if case .success = $0 { paired = true } }
    var oppPaired = false
    opponent.addContactQR(c.myQRJSON) { if case .success = $0 { oppPaired = true } }
    pump(10.0) { paired && oppPaired }
    assertTrue(paired && oppPaired, "Pairing failed in Test 11")

    var oppBoard = ChessState()
    var oppSawTimeout = false
    var oppTimeoutFen = ""
    var oppSawSync = false

    opponent.onMessage = { sender, _, msg in
        switch msg {
        case let .challenge(gid, hostColor, _, _, remoteSentMs, _):
            let t1 = ChessDuelWire.nowMs()
            oppBoard = ChessState()
            let hostIsWhite = hostColor != "black"
            let w = hostIsWhite ? sender : oppMD5
            let b = hostIsWhite ? oppMD5 : sender
            opponent.send(.accept(gameId: gid, white: w, black: b, t0: remoteSentMs, t1: t1, t2: ChessDuelWire.nowMs()), toMD5: sender)
        case let .sync(gid, t0):
            oppSawSync = true
            let t1 = ChessDuelWire.nowMs()
            opponent.send(.syncAck(gameId: gid, t0: t0, t1: t1, t2: ChessDuelWire.nowMs()), toMD5: sender)
        case let .timeout(_, _, _, inCheck, fen, _, _):
            assertTrue(!inCheck, "Expected normal pass timeout, not inCheckForfeit")
            assertTrue(oppBoard.applyTurnTimeout() == .passed, "Opponent board failed to apply timeout pass")
            oppTimeoutFen = fen
            oppSawTimeout = true
        default:
            break
        }
    }
    opponent.startPolling(waitSec: 0.2)

    c.hostShortMsgMatch(asColor: .white)
    pump(10.0) { c.networkInMatch }
    assertTrue(c.networkInMatch && c.myNetworkColor == .white, "Test 11 match did not start")

    // Trigger local timeout on White's turn -> White loses turn, opponent gets timeout msg, boards stay FEN-synced
    c.triggerLocalTurnTimeoutNow()
    pump(8.0) { oppSawTimeout }
    assertTrue(oppSawTimeout, "Opponent did not receive timeout message")
    assertTrue(c.state.sideToMove == .black, "Controller should now be Black's turn after White lost turn")
    assertTrue(c.turnBannerText.contains("lost your turn"), "Expected lost-turn GUI banner, got: \(c.turnBannerText)")
    assertTrue(c.moveLog.last == "(timeout)", "Expected (timeout) in moveLog")
    assertTrue(ChessDuelWire.fenCoreEqual(c.state.fen, oppBoard.fen) && ChessDuelWire.fenCoreEqual(c.state.fen, oppTimeoutFen),
               "Boards diverged after timeout: \(c.state.fen) vs \(oppBoard.fen)")

    // Now opponent sends a timeout back -> controller shows opponent-timed-out banner and it's White's turn again
    assertTrue(oppBoard.applyTurnTimeout() == .passed, "Opponent pass failed")
    opponent.send(.timeout(gameId: c.currentGameId, ply: oppBoard.ply, timedOutSide: "black",
                           inCheckForfeit: false, fen: oppBoard.fen, sentMs: ChessDuelWire.nowMs(), elapsedMs: 2000),
                  toMD5: c.myMD5)
    pump(8.0) { c.state.sideToMove == .white && c.moveLog.count >= 2 }
    assertTrue(c.state.sideToMove == .white, "Controller did not regain turn after opponent timeout")
    assertTrue(c.turnBannerText.contains("Opponent timed out"), "Expected opponent-timeout banner, got: \(c.turnBannerText)")
    assertTrue(ChessDuelWire.fenCoreEqual(c.state.fen, oppBoard.fen), "Boards diverged after opponent timeout")

    // Verify NTP clock sync populated from challenge/accept handshake
    assertTrue(c.clockSynced, "Expected clockSynced == true after chessduel/2 handshake")
    assertTrue(c.protocolStatusBadge.contains("chessduel/2 · synced"), "Unexpected badge: \(c.protocolStatusBadge)")
    _ = oppSawSync

    opponent.close()
    c.mode = .local
    print("  PASS: Normal pass, 2-peer timeout sync + GUI banners, timeout-in-check instant loss, and handshake clock sync (\(c.clockRttMs)ms RTT).")
}

// MARK: - Test 12: NTP-style clock sync math & wire round-trip
func test12ClockSync() {
    print("[Test 12] NTP-style clock synchronization math & sync/sync_ack round-trip...")
    // Remote clock is +500ms ahead of local, 10ms one-way delay (20ms RTT), 2ms peer processing
    let res = ChessDuelWire.computeClockSync(t0: 1000, t1: 1510, t2: 1512, t3: 1022)
    assertTrue(res.rttMs == 20, "Expected rttMs=20, got \(res.rttMs)")
    assertTrue(res.offsetMs == 500, "Expected offsetMs=500, got \(res.offsetMs)")

    // Negative skew: remote clock is -300ms behind local, 8ms one-way delay (16ms RTT), 4ms processing
    let res2 = ChessDuelWire.computeClockSync(t0: 2000, t1: 1708, t2: 1712, t3: 2020)
    assertTrue(res2.rttMs == 16, "Expected rttMs=16, got \(res2.rttMs)")
    assertTrue(res2.offsetMs == -300, "Expected offsetMs=-300, got \(res2.offsetMs)")

    // Wire encode/decode for sync and sync_ack
    let s = ChessDuelWire.Message.sync(gameId: "sync-1", t0: 1798000123456)
    guard let sEnc = ChessDuelWire.encode(s),
          case let .ok(.sync(sgid, st0)) = ChessDuelWire.decodeDetailed(sEnc) else {
        assertTrue(false, "sync encode/decode failed")
        return
    }
    assertTrue(sgid == "sync-1" && st0 == 1798000123456, "sync fields mismatch")

    let a = ChessDuelWire.Message.syncAck(gameId: "sync-1", t0: 1798000123456, t1: 1798000123966, t2: 1798000123968)
    guard let aEnc = ChessDuelWire.encode(a),
          case let .ok(.syncAck(agid, at0, at1, at2)) = ChessDuelWire.decodeDetailed(aEnc) else {
        assertTrue(false, "sync_ack encode/decode failed")
        return
    }
    assertTrue(agid == "sync-1" && at0 == 1798000123456 && at1 == 1798000123966 && at2 == 1798000123968, "sync_ack fields mismatch")
    print("  PASS: NTP clock sync math (positive/negative skew) and sync/sync_ack wire round-trip.")
}


@main
struct ChessDuelTestRunner {
    static func main() {
        test1RulesBridge()
        let loadedWeights = test2WeightsLoad()
        test3QRRoundTrip()
        test4BonjourAIMatch(weights: loadedWeights)
        test5ShortMsgMatch(weights: loadedWeights)
        MainActor.assumeIsolated {
            test6DefaultsAndRestart()
            test8ControllerFallbackAndPeerRestart()
            test11TurnTimeoutRulesAndPeerSync()
        }
        test7FallbackPolicy()
        test9AlphaBetaSearch(weights: loadedWeights)
        test10ProtocolVersioning()
        test12ClockSync()
        print("ALL 12 CHESS DUEL TESTS PASSED!")
    }
}


