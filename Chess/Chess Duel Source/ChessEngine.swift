import Foundation

enum ChessSide: Int, Codable, CaseIterable {
    case white = 0
    case black = 1

    var opposite: ChessSide { self == .white ? .black : .white }
    var label: String { self == .white ? "White" : "Black" }
    var protocolName: String { self == .white ? "white" : "black" }
}

enum ChessPieceKind: Int {
    case pawn = 1, knight = 2, bishop = 3, rook = 4, queen = 5, king = 6
}

struct ChessPiece: Equatable {
    let raw: Int32

    var isEmpty: Bool { raw == 0 }
    var isWhite: Bool { raw >= 1 && raw <= 6 }
    var isBlack: Bool { raw >= 7 && raw <= 12 }
    var side: ChessSide? {
        if isWhite { return .white }
        if isBlack { return .black }
        return nil
    }
    var kind: ChessPieceKind? {
        if raw == 0 { return nil }
        let t = raw <= 6 ? Int(raw) : Int(raw - 6)
        return ChessPieceKind(rawValue: t)
    }
}

enum ChessGameStatus: Int32 {
    case ongoing = 0
    case checkmate = 1
    case stalemate = 2
    case fiftyMove = 3
    case insufficientMaterial = 4
    case threefold = 5

    var reasonString: String {
        switch self {
        case .ongoing: return ""
        case .checkmate: return "checkmate"
        case .stalemate: return "stalemate"
        case .fiftyMove: return "fifty_move"
        case .insufficientMaterial: return "insufficient_material"
        case .threefold: return "threefold"
        }
    }

    var displayReason: String {
        switch self {
        case .ongoing: return "Ongoing"
        case .checkmate: return "Checkmate"
        case .stalemate: return "Stalemate"
        case .fiftyMove: return "50-move draw"
        case .insufficientMaterial: return "Insufficient material"
        case .threefold: return "Threefold repetition"
        }
    }
}

struct ChessState {
    var board: ChessBoard

    init() {
        var b = ChessBoard()
        chess_board_init(&b)
        self.board = b
    }

    init?(fen: String) {
        var b = ChessBoard()
        let rc = fen.withCString { chess_board_from_fen(&b, $0) }
        if rc != 0 { return nil }
        self.board = b
    }

    var sideToMove: ChessSide {
        board.side == CHESS_WHITE ? .white : .black
    }

    var ply: Int { Int(board.ply) }
    var fullmove: Int { Int(board.fullmove) }

    func piece(at sq: Int) -> ChessPiece {
        guard sq >= 0 && sq < 64 else { return ChessPiece(raw: 0) }
        let val = withUnsafeBytes(of: board.sq) { rawBuf -> Int32 in
            rawBuf.bindMemory(to: Int32.self)[sq]
        }
        return ChessPiece(raw: val)
    }

    var fen: String {
        var copy = board
        var buf = [CChar](repeating: 0, count: 160)
        _ = cd_board_fen(&copy, &buf, buf.count)
        return String(cString: buf)
    }

    var status: ChessGameStatus {
        var copy = board
        let raw = cd_board_status(&copy)
        return ChessGameStatus(rawValue: raw) ?? .ongoing
    }

    var resultString: String {
        var copy = board
        guard let ptr = chess_result_str(&copy) else { return "*" }
        return String(cString: ptr)
    }

    func inCheck(_ side: ChessSide) -> Bool {
        var copy = board
        return cd_board_in_check(&copy, Int32(side.rawValue)) != 0
    }

    func kingSquare(_ side: ChessSide) -> Int? {
        var copy = board
        let sq = Int(cd_board_king_sq(&copy, Int32(side.rawValue)))
        return sq >= 0 ? sq : nil
    }

    func legalUCIs() -> [String] {
        var copy = board
        var buf = [CChar](repeating: 0, count: 2048)
        let n = cd_board_legal_ucis(&copy, &buf, buf.count)
        if n <= 0 { return [] }
        let str = String(cString: buf)
        return str.split(separator: "\n").map(String.init)
    }

    func legalTargets(from sq: Int) -> Set<Int> {
        let fromStr = Self.squareName(sq)
        var targets = Set<Int>()
        for uci in legalUCIs() where uci.hasPrefix(fromStr) {
            let toStr = String(uci.dropFirst(2).prefix(2))
            if let toSq = Self.squareIndex(toStr) {
                targets.insert(toSq)
            }
        }
        return targets
    }

    func isPromotionMove(from: Int, to: Int) -> Bool {
        let prefix = Self.squareName(from) + Self.squareName(to)
        return legalUCIs().contains { $0.hasPrefix(prefix) && $0.count == 5 }
    }

    enum TurnTimeoutResult: Int32 {
        case passed = 0
        case inCheckLoss = 1
        case invalid = -1
    }

    mutating func apply(uci: String) -> Bool {
        let rc = uci.withCString { cd_board_apply_uci(&board, $0) }
        return rc == 0
    }

    mutating func applyTurnTimeout() -> TurnTimeoutResult {
        let rc = cd_board_apply_turn_timeout(&board)
        return TurnTimeoutResult(rawValue: rc) ?? .invalid
    }

    static func squareName(_ sq: Int) -> String {
        let file = sq & 7
        let rank = sq >> 3
        let fChar = Character(UnicodeScalar(97 + file)!)
        let rChar = Character(UnicodeScalar(49 + rank)!)
        return "\(fChar)\(rChar)"
    }

    static func squareIndex(_ name: String) -> Int? {
        let chars = Array(name.lowercased())
        guard chars.count >= 2,
              let f = chars[0].asciiValue, f >= 97, f <= 104,
              let r = chars[1].asciiValue, r >= 49, r <= 56 else { return nil }
        return Int(r - 49) * 8 + Int(f - 97)
    }

    static func uciSquares(_ uci: String) -> (from: Int, to: Int)? {
        guard uci.count >= 4,
              let f = squareIndex(String(uci.prefix(2))),
              let t = squareIndex(String(uci.dropFirst(2).prefix(2))) else { return nil }
        return (f, t)
    }
}

final class ChessWeights: @unchecked Sendable {
    private let ptr: OpaquePointer
    let path: String
    let fileName: String
    let gamesTrained: Int

    init(path: String) throws {
        var modelPtr: OpaquePointer?
        var errBuf = [CChar](repeating: 0, count: 256)
        let rc = path.withCString { cPath in
            cd_weights_load(cPath, &modelPtr, &errBuf, errBuf.count)
        }
        guard rc == 0, let valid = modelPtr else {
            let msg = String(cString: errBuf)
            throw NSError(domain: "ChessWeights", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: msg.isEmpty ? "Failed to load weights" : msg])
        }
        self.ptr = valid
        self.path = path
        self.fileName = URL(fileURLWithPath: path).lastPathComponent
        self.gamesTrained = Int(cd_weights_games_trained(valid))
    }

    deinit {
        cd_weights_free(ptr)
    }

    func chooseMove(for state: ChessState) -> String? {
        var board = state.board
        var out = [CChar](repeating: 0, count: 6)
        let rc = cd_weights_choose_move(ptr, &board, &out)
        guard rc == 0 else { return nil }
        return String(cString: out)
    }
}

/* Wrapper around chess_duel_encode / chess_duel_decode / chess_duel_fen_core_equal (chessduel/2) */
struct ChessDuelWire {
    static let protocolVersion: String = CHESS_DUEL_PROTO
    static let turnTimeoutMs: Int = Int(CHESS_DUEL_TURN_TIMEOUT_MS)
    static let turnTimeoutSeconds: TimeInterval = Double(CHESS_DUEL_TURN_TIMEOUT_MS) / 1000.0

    static func nowMs() -> Int64 {
        chess_duel_now_ms()
    }

    static func computeClockSync(t0: Int64, t1: Int64, t2: Int64, t3: Int64) -> (rttMs: Int64, offsetMs: Int64) {
        var rtt: Int64 = 0
        var offset: Int64 = 0
        chess_duel_compute_clock_sync(t0, t1, t2, t3, &rtt, &offset)
        return (rtt, offset)
    }

    enum Message {
        case challenge(gameId: String, hostColor: String, fen: String, timeControl: String, sentMs: Int64 = 0, turnTimeoutMs: Int = Int(CHESS_DUEL_TURN_TIMEOUT_MS))
        case accept(gameId: String, white: String, black: String, t0: Int64 = 0, t1: Int64 = 0, t2: Int64 = 0)
        case move(gameId: String, ply: Int, uci: String, fen: String, sentMs: Int64 = 0, turnDeadlineMs: Int64 = 0)
        case timeout(gameId: String, ply: Int, timedOutSide: String, inCheckForfeit: Bool, fen: String, sentMs: Int64 = 0, elapsedMs: Int = Int(CHESS_DUEL_TURN_TIMEOUT_MS))
        case sync(gameId: String, t0: Int64)
        case syncAck(gameId: String, t0: Int64, t1: Int64, t2: Int64)
        case protoError(gameId: String, expectedProto: String, receivedProto: String, errorMsg: String)
        case gameover(gameId: String, result: String, reason: String)
        case resign(gameId: String)
        case rematch(gameId: String, newGameId: String, swapColors: Bool)
    }

    enum DecodeResult {
        case ok(Message)
        case protocolMismatch(receivedProto: String, gameId: String)
        case invalid
    }

    private static func writeCString<T>(_ str: String, into field: inout T) {
        withUnsafeMutableBytes(of: &field) { dst in
            dst.initializeMemory(as: UInt8.self, repeating: 0)
            for (idx, b) in str.utf8.prefix(dst.count - 1).enumerated() {
                dst[idx] = b
            }
        }
    }

    private static func readCString<T>(_ field: T) -> String {
        var copy = field
        return withUnsafeBytes(of: &copy) { raw in
            let ptr = raw.bindMemory(to: CChar.self).baseAddress!
            return String(cString: ptr)
        }
    }

    static func encode(_ message: Message) -> String? {
        var msg = ChessDuelMsg()
        switch message {
        case let .challenge(gameId, hostColor, fen, timeControl, sentMs, turnTimeoutMs):
            msg.type = CD_MSG_CHALLENGE
            writeCString(gameId, into: &msg.game_id)
            writeCString(hostColor, into: &msg.host_color)
            writeCString(fen, into: &msg.fen)
            writeCString(timeControl, into: &msg.time_control)
            msg.sent_ms = sentMs
            msg.turn_timeout_ms = Int32(turnTimeoutMs)
        case let .accept(gameId, white, black, t0, t1, t2):
            msg.type = CD_MSG_ACCEPT
            writeCString(gameId, into: &msg.game_id)
            writeCString(white, into: &msg.white)
            writeCString(black, into: &msg.black)
            msg.t0 = t0
            msg.t1 = t1
            msg.t2 = t2
        case let .move(gameId, ply, uci, fen, sentMs, turnDeadlineMs):
            msg.type = CD_MSG_MOVE
            writeCString(gameId, into: &msg.game_id)
            msg.ply = Int32(ply)
            writeCString(uci, into: &msg.uci)
            writeCString(fen, into: &msg.fen)
            msg.sent_ms = sentMs
            msg.turn_deadline_ms = turnDeadlineMs
        case let .timeout(gameId, ply, timedOutSide, inCheckForfeit, fen, sentMs, elapsedMs):
            msg.type = CD_MSG_TIMEOUT
            writeCString(gameId, into: &msg.game_id)
            msg.ply = Int32(ply)
            writeCString(timedOutSide, into: &msg.timed_out_side)
            msg.in_check_forfeit = inCheckForfeit ? 1 : 0
            writeCString(fen, into: &msg.fen)
            msg.sent_ms = sentMs
            msg.elapsed_ms = Int32(elapsedMs)
        case let .sync(gameId, t0):
            msg.type = CD_MSG_SYNC
            writeCString(gameId, into: &msg.game_id)
            msg.t0 = t0
        case let .syncAck(gameId, t0, t1, t2):
            msg.type = CD_MSG_SYNC_ACK
            writeCString(gameId, into: &msg.game_id)
            msg.t0 = t0
            msg.t1 = t1
            msg.t2 = t2
        case let .protoError(gameId, expectedProto, receivedProto, errorMsg):
            msg.type = CD_MSG_PROTO_ERROR
            writeCString(gameId, into: &msg.game_id)
            writeCString(expectedProto, into: &msg.expected_proto)
            writeCString(receivedProto, into: &msg.received_proto)
            writeCString(errorMsg, into: &msg.error_msg)
        case let .gameover(gameId, result, reason):
            msg.type = CD_MSG_GAMEOVER
            writeCString(gameId, into: &msg.game_id)
            writeCString(result, into: &msg.result)
            writeCString(reason, into: &msg.reason)
        case let .resign(gameId):
            msg.type = CD_MSG_RESIGN
            writeCString(gameId, into: &msg.game_id)
        case let .rematch(gameId, newGameId, swapColors):
            msg.type = CD_MSG_REMATCH
            writeCString(gameId, into: &msg.game_id)
            writeCString(newGameId, into: &msg.new_game_id)
            msg.swap_colors = swapColors ? 1 : 0
        }
        var buf = [CChar](repeating: 0, count: 1024)
        let n = chess_duel_encode(&msg, &buf, buf.count)
        guard n > 0 else { return nil }
        return String(cString: buf)
    }

    static func decodeDetailed(_ json: String) -> DecodeResult {
        var msg = ChessDuelMsg()
        let rc = json.withCString { chess_duel_decode($0, &msg) }
        if rc == CHESS_DUEL_DECODE_PROTO_MISMATCH {
            return .protocolMismatch(receivedProto: readCString(msg.proto), gameId: readCString(msg.game_id))
        }
        guard rc == CHESS_DUEL_DECODE_OK else { return .invalid }
        let gameId = readCString(msg.game_id)
        switch msg.type {
        case CD_MSG_CHALLENGE:
            return .ok(.challenge(
                gameId: gameId,
                hostColor: readCString(msg.host_color),
                fen: readCString(msg.fen),
                timeControl: readCString(msg.time_control),
                sentMs: msg.sent_ms,
                turnTimeoutMs: Int(msg.turn_timeout_ms)
            ))
        case CD_MSG_ACCEPT:
            return .ok(.accept(
                gameId: gameId,
                white: readCString(msg.white),
                black: readCString(msg.black),
                t0: msg.t0,
                t1: msg.t1,
                t2: msg.t2
            ))
        case CD_MSG_MOVE:
            return .ok(.move(
                gameId: gameId,
                ply: Int(msg.ply),
                uci: readCString(msg.uci),
                fen: readCString(msg.fen),
                sentMs: msg.sent_ms,
                turnDeadlineMs: msg.turn_deadline_ms
            ))
        case CD_MSG_TIMEOUT:
            return .ok(.timeout(
                gameId: gameId,
                ply: Int(msg.ply),
                timedOutSide: readCString(msg.timed_out_side),
                inCheckForfeit: msg.in_check_forfeit != 0,
                fen: readCString(msg.fen),
                sentMs: msg.sent_ms,
                elapsedMs: Int(msg.elapsed_ms)
            ))
        case CD_MSG_SYNC:
            return .ok(.sync(gameId: gameId, t0: msg.t0))
        case CD_MSG_SYNC_ACK:
            return .ok(.syncAck(gameId: gameId, t0: msg.t0, t1: msg.t1, t2: msg.t2))
        case CD_MSG_PROTO_ERROR:
            return .ok(.protoError(
                gameId: gameId,
                expectedProto: readCString(msg.expected_proto),
                receivedProto: readCString(msg.received_proto),
                errorMsg: readCString(msg.error_msg)
            ))
        case CD_MSG_GAMEOVER:
            return .ok(.gameover(
                gameId: gameId,
                result: readCString(msg.result),
                reason: readCString(msg.reason)
            ))
        case CD_MSG_RESIGN:
            return .ok(.resign(gameId: gameId))
        case CD_MSG_REMATCH:
            return .ok(.rematch(
                gameId: gameId,
                newGameId: readCString(msg.new_game_id),
                swapColors: msg.swap_colors != 0
            ))
        default:
            return .invalid
        }
    }

    static func decode(_ json: String) -> Message? {
        if case let .ok(msg) = decodeDetailed(json) {
            return msg
        }
        return nil
    }

    static func fenCoreEqual(_ a: String, _ b: String) -> Bool {
        a.withCString { ca in
            b.withCString { cb in
                chess_duel_fen_core_equal(ca, cb) != 0
            }
        }
    }
}
