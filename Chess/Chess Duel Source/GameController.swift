import AppKit
import Foundation
import SwiftUI

/// Set by the app before the controller is created so the GUI boots on the setup splash.
/// Tests construct the controller directly and keep the original auto-start behavior.
enum ChessDuelLaunch {
    static var startOnSetupScreen = false
}

enum PlayMode: String, CaseIterable, Identifiable {
    case local = "This Mac"
    case bonjour = "Bonjour"
    case shortMsg = "shortMSG"
    var id: String { rawValue }
}

/// Which network transport is carrying the current peer match.
enum ActiveTransport: Equatable {
    case none
    case bonjour
    case shortMsg
    case shortMsgFallback   // Bonjour was tried first and shortMSG took over

    var isShortMsg: Bool { self == .shortMsg || self == .shortMsgFallback }

    var pillText: String {
        switch self {
        case .none: return ""
        case .bonjour: return "Bonjour"
        case .shortMsg: return "shortMSG"
        case .shortMsgFallback: return "shortMSG (Bonjour fallback)"
        }
    }
}

/// Pure decision logic for Bonjour -> shortMSG fallback (unit-tested).
enum FallbackPolicy {
    /// Bonjour gets this many seconds to connect and complete the challenge/accept handshake.
    static let handshakeTimeout: TimeInterval = 5.0
    /// When no Bonjour peer is visible, wait this long for discovery before falling back.
    static let discoveryTimeout: TimeInterval = 3.0

    /// Returns a human-readable reason to fall back, or nil to keep waiting on / using Bonjour.
    static func fallbackReason(bonjourPeerAvailable: Bool,
                               bonjourConnected: Bool,
                               handshakeComplete: Bool,
                               elapsed: TimeInterval,
                               shortMsgAvailable: Bool) -> String? {
        guard shortMsgAvailable else { return nil }
        if handshakeComplete { return nil }
        if !bonjourPeerAvailable {
            return elapsed >= discoveryTimeout ? "No Bonjour peer found" : nil
        }
        if elapsed >= handshakeTimeout {
            return bonjourConnected ? "Bonjour handshake timed out" : "Bonjour connection failed"
        }
        return nil
    }

    /// Immediate failure (connection error) -> fall back right away if shortMSG is usable.
    static func shouldFallbackOnFailure(shortMsgAvailable: Bool, handshakeComplete: Bool) -> Bool {
        shortMsgAvailable && !handshakeComplete
    }
}

@MainActor
final class ChessDuelController: ObservableObject {
    /// Result of the last Coin Toss color choice (GUI note only), e.g. "Coin toss: you are White (first)".
    @Published var coinTossNote: String = ""

    // Boot splash / setup screen
    @Published var showSetupScreen: Bool = ChessDuelLaunch.startOnSetupScreen

    // Game Over popup (shown by the GUI app; OK restarts)
    @Published var showGameOverPopup: Bool = false
    @Published var gameOverHeadline: String = ""
    @Published var gameOverDetail: String = ""

    // Undo history (This Mac mode only): position before each move + score counters.
    private struct UndoEntry {
        let fen: String
        let lastMove: (from: Int, to: Int)?
        let logCount: Int
        let whiteWins: Int
        let draws: Int
        let blackWins: Int
        let gamesPlayed: Int
    }
    private var undoStack: [UndoEntry] = []

    // Mode
    @Published var mode: PlayMode = .local {
        didSet { handleModeChanged(from: oldValue, to: mode) }
    }

    // Board & game state
    @Published var state = ChessState()
    @Published var selectedSquare: Int? = nil
    @Published var legalTargets: Set<Int> = []
    @Published var lastMove: (from: Int, to: Int)? = nil
    @Published var pendingPromotion: (from: Int, to: Int)? = nil
    @Published var flipped: Bool = false
    @Published var moveLog: [String] = []
    @Published var statusText: String = "White to move"
    @Published var gameEnded: Bool = false
    @Published var whiteWins: Int = 0
    @Published var draws: Int = 0
    @Published var blackWins: Int = 0

    // Local mode options
    @Published var whiteIsAI: Bool = true { didSet { scheduleAIIfNeeded() } }
    @Published var blackIsAI: Bool = true { didSet { scheduleAIIfNeeded() } }
    @Published var autoRematch: Bool = true

    // Network player options
    @Published var myPlayerIsAI: Bool = true { didSet { scheduleAIIfNeeded() } }
    @Published var networkInMatch: Bool = false
    @Published var myNetworkColor: ChessSide = .white
    @Published var currentGameId: String = ""
    @Published var hostPreferredColor: ChessSide = .white

    // Bonjour state
    @Published var bonjourPeers: [BonjourPeer] = []
    @Published var bonjourConnected: Bool = false
    @Published var bonjourStatus: String = "Searching local network…"
    private var bonjourTransport: BonjourChessTransport?
    private var bonjourPeerName: String = ""
    private var bonjourHandshakeDone: Bool = false
    private var fallbackGeneration: UInt64 = 0
    private var fallbackStartedAt: Date? = nil
    private var fallbackColor: ChessSide = .white
    private var pendingFallbackPeer: BonjourPeer? = nil

    /// Active transport for the current peer match (drives routing + status pill).
    @Published var activeTransport: ActiveTransport = .none
    @Published var transportPill: String = ""
    /// Auto-fallback from Bonjour to shortMSG (toggle in the Bonjour panel).
    @Published var autoFallbackToShortMsg: Bool = true
    @Published var gamesPlayed: Int = 0

    // chessduel/2: 2.0s turn clock, timeout feedback banner, protocol alert & NTP clock sync
    @Published var turnTimeRemaining: Double = ChessDuelWire.turnTimeoutSeconds
    @Published var turnClockActive: Bool = false
    @Published var turnBannerText: String = ""
    @Published var turnBannerIsWarning: Bool = false
    @Published var protocolAlertMessage: String? = nil
    @Published var clockSynced: Bool = false
    @Published var clockRttMs: Int64 = 0
    @Published var clockOffsetMs: Int64 = 0

    var protocolStatusBadge: String {
        if mode != .local && clockSynced {
            return "\(ChessDuelWire.protocolVersion) · synced (\(clockRttMs)ms RTT)"
        }
        return ChessDuelWire.protocolVersion
    }

    private var turnTimer: Timer? = nil
    private var turnDeadlineDate: Date? = nil
    private var remoteWatchdogDate: Date? = nil
    private var turnIsLocal: Bool = true
    private var turnToken: UInt64 = 0
    private var bannerToken: UInt64 = 0
    private var aiGeneration: UInt64 = 0

    // shortMSG state
    @Published var relayURL: String
    @Published var displayName: String
    @Published var shortMsgReady: Bool = false
    @Published var shortMsgStatus: String = "Not connected"
    @Published var shortMsgError: String? = nil
    @Published var myMD5: String = ""
    @Published var myQRJSON: String = ""
    @Published var myQRImage: NSImage? = nil
    @Published var contacts: [ShortMsgContact] = []
    @Published var selectedFriend: ShortMsgContact? = nil
    @Published var showQRSheet: Bool = false
    @Published var shortMsgWaitingForChallenge: Bool = false
    private let shortMsgTransport = ShortMsgChessTransport()
    private var activeOpponentMD5: String = ""

    // AI weights state
    @Published var weightsFileName: String = "None (random legal)"
    @Published var weightsGamesTrained: Int = 0
    @Published var weightsError: String? = nil
    @Published var aiThinking: Bool = false
    private var weights: ChessWeights? = nil
    private var weightsPath: String? = nil

    private let aiQueue = DispatchQueue(label: "local.chessduel.ai", qos: .userInitiated)
    private var gameGeneration: UInt64 = 0

    init() {
        let envRelay = ProcessInfo.processInfo.environment["SHORTMSG_RELAY"]
        let savedRelay = UserDefaults.standard.string(forKey: "chessduel.relayURL")
        self.relayURL = (envRelay?.isEmpty == false ? envRelay! : (savedRelay?.isEmpty == false ? savedRelay! : "http://74.208.198.201"))

        let savedName = UserDefaults.standard.string(forKey: "chessduel.displayName")
        let defaultName = Host.current().localizedName ?? NSUserName()
        self.displayName = (savedName?.isEmpty == false ? savedName! : defaultName)

        setupShortMsgCallbacks()
        autoLoadWeights()
        updateStatusBanner()
        if !showSetupScreen {
            startTurnClock()
        }
        scheduleAIIfNeeded()
    }

    // MARK: - Weights Loading

    func autoLoadWeights() {
        let fm = FileManager.default
        let candidates: [URL] = [
            Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("chess_weights.json"),
            URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Desktop/TTT/Chess/chess_weights.json")
        ]
        for url in candidates {
            if fm.fileExists(atPath: url.path) {
                loadWeights(from: url)
                return
            }
        }
    }

    func loadWeights(from url: URL) {
        do {
            let loaded = try ChessWeights(path: url.path)
            self.weights = loaded
            self.weightsPath = url.path
            self.weightsFileName = loaded.fileName
            self.weightsGamesTrained = loaded.gamesTrained
            self.weightsError = nil
        } catch {
            self.weightsError = error.localizedDescription
        }
    }

    func reloadWeights() {
        if let path = weightsPath {
            loadWeights(from: URL(fileURLWithPath: path))
        } else {
            autoLoadWeights()
        }
    }

    func openWeightsPanel() {
        let panel = NSOpenPanel()
        panel.title = "Choose chess_weights.json"
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if let path = weightsPath {
            panel.directoryURL = URL(fileURLWithPath: path).deletingLastPathComponent()
        }
        if panel.runModal() == .OK, let url = panel.url {
            loadWeights(from: url)
        }
    }

    // MARK: - Mode Switching

    private func handleModeChanged(from old: PlayMode, to new: PlayMode) {
        pendingPromotion = nil
        selectedSquare = nil
        legalTargets = []

        cancelFallbackWatch()
        bonjourHandshakeDone = false

        if old == .bonjour {
            bonjourTransport?.stop()
            bonjourTransport = nil
            bonjourConnected = false
            bonjourPeers = []
            networkInMatch = false
            if new != .shortMsg { shortMsgTransport.stopPolling() }
        } else if old == .shortMsg {
            shortMsgWaitingForChallenge = false
            networkInMatch = false
            if new != .bonjour { shortMsgTransport.stopPolling() }
        }
        activeTransport = .none
        transportPill = ""
        clockSynced = false
        clockRttMs = 0
        clockOffsetMs = 0
        protocolAlertMessage = nil
        stopTurnClock()

        switch new {
        case .local:
            resetBoard()
            if !showSetupScreen { startTurnClock() }
            scheduleAIIfNeeded()
        case .bonjour:
            resetBoard()
            statusText = "Choose a nearby Mac to play"
            startBonjour()
            // Pre-open shortMSG so an automatic fallback can send a challenge right away.
            initShortMsgIfNeeded()
        case .shortMsg:
            resetBoard()
            statusText = "Exchange QR codes, then Host or Join"
            initShortMsgIfNeeded()
        }
    }

    // MARK: - Board Interaction

    var canLocalHumanMove: Bool {
        if gameEnded || aiThinking || pendingPromotion != nil { return false }
        switch mode {
        case .local:
            return state.sideToMove == .white ? !whiteIsAI : !blackIsAI
        case .bonjour, .shortMsg:
            return networkInMatch && !myPlayerIsAI && state.sideToMove == myNetworkColor
        }
    }

    var isCurrentTurnAI: Bool {
        if gameEnded { return false }
        switch mode {
        case .local:
            return state.sideToMove == .white ? whiteIsAI : blackIsAI
        case .bonjour, .shortMsg:
            return networkInMatch && myPlayerIsAI && state.sideToMove == myNetworkColor
        }
    }

    func squareTapped(_ sq: Int) {
        guard canLocalHumanMove else { return }

        if let sel = selectedSquare {
            if sq == sel {
                selectedSquare = nil
                legalTargets = []
                return
            }
            if legalTargets.contains(sq) {
                if state.isPromotionMove(from: sel, to: sq) {
                    pendingPromotion = (sel, sq)
                    return
                }
                let uci = ChessState.squareName(sel) + ChessState.squareName(sq)
                selectedSquare = nil
                legalTargets = []
                submitLocalMove(uci)
                return
            }
        }

        let pc = state.piece(at: sq)
        if pc.side == state.sideToMove {
            selectedSquare = sq
            legalTargets = state.legalTargets(from: sq)
        } else {
            selectedSquare = nil
            legalTargets = []
        }
    }

    func completePromotion(choice: String) {
        guard let promo = pendingPromotion else { return }
        pendingPromotion = nil
        selectedSquare = nil
        legalTargets = []
        let uci = ChessState.squareName(promo.from) + ChessState.squareName(promo.to) + choice
        submitLocalMove(uci)
    }

    func cancelPromotion() {
        pendingPromotion = nil
    }

    /// Restart / New Game - works in every mode.
    /// Local: reset board + history and let the AI open if White is AI.
    /// Peer modes: if a game was started with a reachable opponent, send a fresh rematch
    /// (new game_id, colors swapped) over the active transport; otherwise reset locally.
    func newGame() {
        switch mode {
        case .local:
            resetBoard()
            if !showSetupScreen { startTurnClock() }
            scheduleAIIfNeeded()
        case .bonjour, .shortMsg:
            if canSendPeerRestart {
                sendRematch()
            } else {
                networkInMatch = false
                resetBoard()
                statusText = mode == .bonjour ? "Choose a nearby Mac to play" : "Exchange QR codes, then Host or Join"
            }
        }
    }

    private var canSendPeerRestart: Bool {
        guard !currentGameId.isEmpty else { return false }
        switch activeTransport {
        case .bonjour: return bonjourConnected
        case .shortMsg, .shortMsgFallback: return !activeOpponentMD5.isEmpty
        case .none: return false
        }
    }

    func resignGame() {
        guard !gameEnded else { return }
        switch mode {
        case .local:
            let loser = state.sideToMove
            let result = (loser == .white) ? "0-1" : "1-0"
            finishGame(result: result, reason: "resign")
        case .bonjour, .shortMsg:
            guard networkInMatch else { return }
            sendToPeer(.resign(gameId: currentGameId))
            let result = (myNetworkColor == .white) ? "0-1" : "1-0"
            finishGame(result: result, reason: "resign")
        }
    }

    private func resetBoard(fen: String? = nil) {
        gameGeneration &+= 1
        aiGeneration &+= 1
        stopTurnClock()
        turnBannerText = ""
        turnBannerIsWarning = false
        showGameOverPopup = false
        undoStack.removeAll()
        aiThinking = false
        pendingPromotion = nil
        selectedSquare = nil
        legalTargets = []
        lastMove = nil
        moveLog = []
        gameEnded = false
        if let fen, !fen.isEmpty, let custom = ChessState(fen: fen) {
            state = custom
        } else {
            state = ChessState()
        }
        updateStatusBanner()
    }

    private func submitLocalMove(_ uci: String) {
        guard !gameEnded else { return }
        let undoEntry = UndoEntry(fen: state.fen, lastMove: lastMove, logCount: moveLog.count,
                                  whiteWins: whiteWins, draws: draws, blackWins: blackWins, gamesPlayed: gamesPlayed)
        guard state.apply(uci: uci) else { return }
        aiGeneration &+= 1
        if mode == .local { undoStack.append(undoEntry) }

        if let pair = ChessState.uciSquares(uci) {
            lastMove = pair
        }
        moveLog.append(uci)

        let ply = state.ply
        let fenAfter = state.fen
        let st = state.status
        let nowMs = ChessDuelWire.nowMs()

        if mode != .local, networkInMatch {
            sendToPeer(.move(gameId: currentGameId, ply: ply, uci: uci, fen: fenAfter,
                             sentMs: nowMs, turnDeadlineMs: nowMs + Int64(ChessDuelWire.turnTimeoutMs)))
        }

        if st != .ongoing {
            let res = state.resultString
            let reason = st.reasonString
            if mode != .local, networkInMatch {
                sendToPeer(.gameover(gameId: currentGameId, result: res, reason: reason))
            }
            finishGame(result: res, reason: reason)
        } else {
            updateStatusBanner()
            startTurnClock()
            scheduleAIIfNeeded()
        }
    }

    private func finishGame(result: String, reason: String) {
        guard !gameEnded else { return }
        gameEnded = true
        aiGeneration &+= 1
        stopTurnClock()
        aiThinking = false
        selectedSquare = nil
        legalTargets = []
        pendingPromotion = nil

        if result == "1-0" { whiteWins += 1 }
        else if result == "0-1" { blackWins += 1 }
        else { draws += 1 }

        let niceReason = formatReason(reason, result: result)
        switch result {
        case "1-0": statusText = "White wins (1-0) — \(niceReason)"
        case "0-1": statusText = "Black wins (0-1) — \(niceReason)"
        default: statusText = "Draw (1/2-1/2) — \(niceReason)"
        }

        gamesPlayed += 1

        if ChessDuelLaunch.startOnSetupScreen {
            // GUI app: show the Game Over popup and wait for OK before restarting.
            prepareGameOverPopup(result: result, reason: reason)
            showGameOverPopup = true
        } else if autoRematch {
            let gen = gameGeneration
            statusText += " - restarting…"
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self, self.gameGeneration == gen, self.gameEnded, self.autoRematch else { return }
                if self.mode == .local {
                    self.resetBoard()
                    if !self.showSetupScreen { self.startTurnClock() }
                    self.scheduleAIIfNeeded()
                } else if self.canSendPeerRestart {
                    // Exactly one side starts the next game: the side that just played White.
                    if self.myNetworkColor == .white {
                        self.sendRematch()
                    }
                }
            }
        }
    }

    private func updateStatusBanner() {
        if gameEnded { return }
        let side = state.sideToMove.label
        let checkSuffix = state.inCheck(state.sideToMove) ? " — Check!" : ""
        switch mode {
        case .local:
            statusText = "\(side) to move\(checkSuffix)"
        case .bonjour, .shortMsg:
            if networkInMatch {
                let whose = (state.sideToMove == myNetworkColor) ? "Your turn (\(side))" : "Opponent's turn (\(side))"
                statusText = "\(whose)\(checkSuffix)"
            }
        }
    }

    private func formatReason(_ reason: String, result: String) -> String {
        if reason == "timeout_in_check" {
            let loser = (result == "1-0") ? "Black" : "White"
            return "\(loser) timed out while in check"
        }
        return reason.replacingOccurrences(of: "_", with: " ").capitalized
    }

    // MARK: - 2.0-Second Turn Clock & Timeout Handling

    private func showTurnBanner(_ text: String, warning: Bool = true) {
        bannerToken &+= 1
        let tok = bannerToken
        turnBannerText = text
        turnBannerIsWarning = warning
        DispatchQueue.main.asyncAfter(deadline: .now() + 4.0) { [weak self] in
            guard let self, self.bannerToken == tok else { return }
            self.turnBannerText = ""
            self.turnBannerIsWarning = false
        }
    }

    private func stopTurnClock() {
        turnTimer?.invalidate()
        turnTimer = nil
        turnDeadlineDate = nil
        remoteWatchdogDate = nil
        turnClockActive = false
        turnToken &+= 1
    }

    private func startTurnClock(remoteSentMs: Int64? = nil) {
        turnTimer?.invalidate()
        turnTimer = nil
        turnToken &+= 1

        guard !showSetupScreen, !gameEnded else {
            turnClockActive = false
            return
        }
        if mode != .local && !networkInMatch {
            turnClockActive = false
            return
        }

        let tok = turnToken
        let isLocal = (mode == .local) || (state.sideToMove == myNetworkColor)
        turnIsLocal = isLocal

        let now = Date()
        let baseSec = ChessDuelWire.turnTimeoutSeconds
        let halfRttSec = clockSynced ? max(0.0, Double(clockRttMs) / 2000.0) : 0.0

        let deadline: Date
        if isLocal {
            if let rSent = remoteSentMs, rSent > 0, clockSynced {
                // Convert remote send timestamp into local clock and account for one-way transit
                let localSentMs = rSent - clockOffsetMs
                let nowMs = ChessDuelWire.nowMs()
                let transitSec = max(0.0, min(0.25, Double(nowMs - localSentMs) / 1000.0 - halfRttSec))
                deadline = now.addingTimeInterval(max(0.1, baseSec - transitSec))
            } else {
                deadline = now.addingTimeInterval(baseSec)
            }
            remoteWatchdogDate = nil
        } else {
            // Opponent's visual 2.0s countdown accounts for one-way transit; watchdog adds full RTT + 1.0s grace
            deadline = now.addingTimeInterval(baseSec + halfRttSec)
            remoteWatchdogDate = now.addingTimeInterval(baseSec + (halfRttSec * 2.0) + 1.0)
        }

        turnDeadlineDate = deadline
        turnTimeRemaining = max(0.0, deadline.timeIntervalSince(now))
        turnClockActive = true

        let timer = Timer(timeInterval: 0.05, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.tickTurnClock(token: tok)
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        turnTimer = timer
    }

    private func tickTurnClock(token: UInt64) {
        guard token == turnToken, turnClockActive, !gameEnded, !showSetupScreen else { return }
        let now = Date()
        if let deadline = turnDeadlineDate {
            turnTimeRemaining = max(0.0, deadline.timeIntervalSince(now))
            if turnIsLocal && now >= deadline {
                handleLocalTurnTimeout(token: token)
                return
            }
        }
        if !turnIsLocal, let watchdog = remoteWatchdogDate, now >= watchdog {
            handleRemoteSilenceTimeout(token: token)
        }
    }

    /// Force-expire the active local turn (used by timer and unit tests).
    func triggerLocalTurnTimeoutNow() {
        guard !gameEnded else { return }
        handleLocalTurnTimeout(token: turnToken)
    }

    private func handleLocalTurnTimeout(token: UInt64) {
        guard token == turnToken, !gameEnded, !showSetupScreen else { return }
        stopTurnClock()
        aiGeneration &+= 1
        aiThinking = false
        selectedSquare = nil
        legalTargets = []
        pendingPromotion = nil

        let timedOutSide = state.sideToMove
        let undoEntry = UndoEntry(fen: state.fen, lastMove: lastMove, logCount: moveLog.count,
                                  whiteWins: whiteWins, draws: draws, blackWins: blackWins, gamesPlayed: gamesPlayed)
        let nowMs = ChessDuelWire.nowMs()
        let passResult = state.applyTurnTimeout()

        switch passResult {
        case .inCheckLoss:
            let winner = (timedOutSide == .white) ? "0-1" : "1-0"
            if mode != .local && networkInMatch {
                sendToPeer(.timeout(gameId: currentGameId, ply: state.ply,
                                    timedOutSide: timedOutSide.protocolName,
                                    inCheckForfeit: true, fen: state.fen,
                                    sentMs: nowMs, elapsedMs: ChessDuelWire.turnTimeoutMs))
                sendToPeer(.gameover(gameId: currentGameId, result: winner, reason: "timeout_in_check"))
            }
            showTurnBanner("⏱ 2.0s expired while in check — \(timedOutSide.label) loses!", warning: true)
            finishGame(result: winner, reason: "timeout_in_check")

        case .passed:
            if mode == .local { undoStack.append(undoEntry) }
            lastMove = nil
            moveLog.append("(timeout)")

            if mode != .local && networkInMatch {
                sendToPeer(.timeout(gameId: currentGameId, ply: state.ply,
                                    timedOutSide: timedOutSide.protocolName,
                                    inCheckForfeit: false, fen: state.fen,
                                    sentMs: nowMs, elapsedMs: ChessDuelWire.turnTimeoutMs))
                showTurnBanner("⏱ 2.0s expired — you lost your turn!", warning: true)
            } else {
                showTurnBanner("⏱ 2.0s expired — \(timedOutSide.label) lost its turn!", warning: true)
            }

            let st = state.status
            if st != .ongoing {
                let res = state.resultString
                let reason = st.reasonString
                if mode != .local && networkInMatch {
                    sendToPeer(.gameover(gameId: currentGameId, result: res, reason: reason))
                }
                finishGame(result: res, reason: reason)
            } else {
                updateStatusBanner()
                startTurnClock()
                scheduleAIIfNeeded()
            }

        case .invalid:
            break
        }
    }

    private func handleRemoteSilenceTimeout(token: UInt64) {
        guard token == turnToken, !gameEnded, mode != .local, networkInMatch else { return }
        guard state.sideToMove != myNetworkColor else { return }
        stopTurnClock()

        let timedOutSide = state.sideToMove
        let nowMs = ChessDuelWire.nowMs()
        let passResult = state.applyTurnTimeout()

        switch passResult {
        case .inCheckLoss:
            let winner = (myNetworkColor == .white) ? "1-0" : "0-1"
            sendToPeer(.timeout(gameId: currentGameId, ply: state.ply,
                                timedOutSide: timedOutSide.protocolName,
                                inCheckForfeit: true, fen: state.fen,
                                sentMs: nowMs, elapsedMs: ChessDuelWire.turnTimeoutMs))
            sendToPeer(.gameover(gameId: currentGameId, result: winner, reason: "timeout_in_check"))
            showTurnBanner("⏱ Opponent timed out while in check — you win!", warning: true)
            finishGame(result: winner, reason: "timeout_in_check")

        case .passed:
            lastMove = nil
            moveLog.append("(timeout)")
            sendToPeer(.timeout(gameId: currentGameId, ply: state.ply,
                                timedOutSide: timedOutSide.protocolName,
                                inCheckForfeit: false, fen: state.fen,
                                sentMs: nowMs, elapsedMs: ChessDuelWire.turnTimeoutMs))
            showTurnBanner("⏱ Opponent timed out (2.0s) — opponent lost their turn! Your move.", warning: true)
            let st = state.status
            if st != .ongoing {
                let res = state.resultString
                let reason = st.reasonString
                sendToPeer(.gameover(gameId: currentGameId, result: res, reason: reason))
                finishGame(result: res, reason: reason)
            } else {
                updateStatusBanner()
                startTurnClock()
                scheduleAIIfNeeded()
            }

        case .invalid:
            break
        }
    }

    func dismissProtocolAlert() {
        protocolAlertMessage = nil
    }

    private func handleProtocolMismatch(receivedProto: String, peerLabel: String) {
        cancelFallbackWatch()
        stopTurnClock()
        networkInMatch = false
        clockSynced = false
        let shown = receivedProto.isEmpty ? "unknown" : receivedProto
        let msg = "Protocol mismatch: peer uses \(shown) — both sides must upgrade to \(ChessDuelWire.protocolVersion)"
        protocolAlertMessage = msg
        statusText = msg
        if mode == .bonjour {
            bonjourStatus = msg
        } else if mode == .shortMsg {
            shortMsgStatus = "Protocol mismatch (\(peerLabel))"
            shortMsgError = msg
        }
    }

    // MARK: - AI Scheduling

    private func scheduleAIIfNeeded() {
        guard !showSetupScreen else { return }   // hold play while the setup splash is showing
        guard isCurrentTurnAI, !aiThinking else { return }
        aiThinking = true
        let snapshot = state
        let model = weights
        let gen = gameGeneration
        let aiGen = aiGeneration

        aiQueue.async { [weak self] in
            let chosen: String?
            if let model {
                chosen = model.chooseMove(for: snapshot)
            } else {
                chosen = snapshot.legalUCIs().randomElement()
            }
            // Tiny visual pacing for AI vs AI so moves are observable
            Thread.sleep(forTimeInterval: 0.06)
            DispatchQueue.main.async {
                guard let self, self.gameGeneration == gen, self.aiGeneration == aiGen else { return }
                self.aiThinking = false
                guard self.isCurrentTurnAI, let uci = chosen else { return }
                self.submitLocalMove(uci)
            }
        }
    }

    // MARK: - Bonjour Mode

    private func startBonjour() {
        let localName = (Host.current().localizedName ?? "Mac") + " (Chess)"
        let transport = BonjourChessTransport(localName: localName)
        transport.onPeersChanged = { [weak self] peers in
            self?.bonjourPeers = peers
        }
        transport.onConnectionChanged = { [weak self] connected, msg in
            guard let self else { return }
            self.bonjourConnected = connected
            if self.activeTransport == .bonjour || self.activeTransport == .none {
                self.bonjourStatus = msg
            }
            if !connected {
                if self.fallbackStartedAt != nil, !self.bonjourHandshakeDone {
                    self.performFallback(reason: "Bonjour connection failed")
                } else if self.activeTransport == .bonjour {
                    self.networkInMatch = false
                }
            }
        }
        transport.onMessage = { [weak self] msg in
            self?.handleNetworkMessage(msg, senderMD5: "bonjour-peer", senderName: self?.bonjourPeerName ?? "Peer", via: .bonjour)
        }
        transport.onProtocolMismatch = { [weak self] receivedProto, _ in
            self?.handleProtocolMismatch(receivedProto: receivedProto, peerLabel: self?.bonjourPeerName ?? "Bonjour peer")
        }
        bonjourTransport = transport
        bonjourStatus = "Advertising as \(localName)…"
        transport.start()
    }

    func challengeBonjourPeer(_ peer: BonjourPeer, asColor: ChessSide) {
        guard let transport = bonjourTransport else { return }
        bonjourPeerName = peer.name
        hostPreferredColor = asColor
        let gameId = "bj-\(Int(Date().timeIntervalSince1970))-\(Int.random(in: 100...999))"
        currentGameId = gameId
        networkInMatch = false
        activeTransport = .bonjour
        transportPill = ActiveTransport.bonjour.pillText
        bonjourHandshakeDone = false
        beginFallbackWatch(peer: peer, asColor: asColor)
        bonjourStatus = "Connecting to \(peer.name)…"
        transport.connect(to: peer) { [weak self] in
            guard let self, self.currentGameId == gameId, !self.activeTransport.isShortMsg else { return }
            let fen = ChessState().fen
            self.bonjourStatus = "Challenge sent to \(peer.name)…"
            transport.send(.challenge(gameId: gameId, hostColor: asColor.protocolName, fen: fen,
                                      timeControl: "2s/move", sentMs: ChessDuelWire.nowMs(),
                                      turnTimeoutMs: ChessDuelWire.turnTimeoutMs))
        }
    }

    /// "Find Match": challenge the first visible Bonjour peer, or fall back to shortMSG if none appears.
    func findMatch(asColor: ChessSide) {
        if let peer = bonjourPeers.first {
            challengeBonjourPeer(peer, asColor: asColor)
        } else {
            hostPreferredColor = asColor
            activeTransport = .bonjour
            transportPill = ActiveTransport.bonjour.pillText
            bonjourHandshakeDone = false
            bonjourStatus = "Looking for a Bonjour peer…"
            beginFallbackWatch(peer: nil, asColor: asColor)
        }
    }

    private var shortMsgFallbackAvailable: Bool {
        autoFallbackToShortMsg && !relayURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && selectedFriend != nil
    }

    private func beginFallbackWatch(peer: BonjourPeer?, asColor: ChessSide) {
        fallbackGeneration &+= 1
        let gen = fallbackGeneration
        fallbackStartedAt = Date()
        fallbackColor = asColor
        pendingFallbackPeer = peer
        scheduleFallbackCheck(gen: gen)
    }

    private func scheduleFallbackCheck(gen: UInt64) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            guard let self, self.fallbackGeneration == gen, let started = self.fallbackStartedAt else { return }
            let peerAvailable = self.pendingFallbackPeer != nil || !self.bonjourPeers.isEmpty
            if let reason = FallbackPolicy.fallbackReason(
                bonjourPeerAvailable: peerAvailable,
                bonjourConnected: self.bonjourConnected,
                handshakeComplete: self.bonjourHandshakeDone,
                elapsed: Date().timeIntervalSince(started),
                shortMsgAvailable: self.shortMsgFallbackAvailable
            ) {
                self.performFallback(reason: reason)
                return
            }
            // A peer appeared while we were waiting for discovery: challenge it over Bonjour.
            if self.pendingFallbackPeer == nil, let peer = self.bonjourPeers.first, !self.bonjourHandshakeDone {
                self.cancelFallbackWatch()
                self.challengeBonjourPeer(peer, asColor: self.fallbackColor)
                return
            }
            if !self.bonjourHandshakeDone {
                self.scheduleFallbackCheck(gen: gen)
            }
        }
    }

    private func performFallback(reason: String) {
        guard fallbackStartedAt != nil, !bonjourHandshakeDone else { return }
        guard FallbackPolicy.shouldFallbackOnFailure(shortMsgAvailable: shortMsgFallbackAvailable,
                                                     handshakeComplete: bonjourHandshakeDone) else { return }
        cancelFallbackWatch()
        bonjourTransport?.disconnect()
        guard let friend = selectedFriend else { return }

        activeTransport = .shortMsgFallback
        transportPill = ActiveTransport.shortMsgFallback.pillText
        activeOpponentMD5 = friend.md5
        hostPreferredColor = fallbackColor
        networkInMatch = false
        let gameId = "fb-\(Int(Date().timeIntervalSince1970))-\(Int.random(in: 100...999))"
        currentGameId = gameId
        let fen = ChessState().fen
        bonjourStatus = "\(reason) -> shortMSG fallback to \(friend.name)"
        shortMsgStatus = "Fallback: challenging \(friend.name) over shortMSG…"
        statusText = "\(reason) - using shortMSG fallback…"
        if !shortMsgReady { initShortMsgIfNeeded() }
        shortMsgTransport.startPolling(waitSec: 0.5)
        shortMsgTransport.send(.challenge(gameId: gameId, hostColor: fallbackColor.protocolName, fen: fen,
                                          timeControl: "2s/move", sentMs: ChessDuelWire.nowMs(),
                                          turnTimeoutMs: ChessDuelWire.turnTimeoutMs),
                               toMD5: friend.md5) { [weak self] err in
            guard let self else { return }
            if let err {
                self.shortMsgError = err.localizedDescription
                self.shortMsgStatus = "shortMSG fallback challenge failed"
            }
        }
    }

    private func cancelFallbackWatch() {
        fallbackGeneration &+= 1
        fallbackStartedAt = nil
        pendingFallbackPeer = nil
    }

    // MARK: - Transport routing

    private func sendToPeer(_ msg: ChessDuelWire.Message) {
        switch activeTransport {
        case .bonjour:
            bonjourTransport?.send(msg)
        case .shortMsg, .shortMsgFallback:
            if !activeOpponentMD5.isEmpty { shortMsgTransport.send(msg, toMD5: activeOpponentMD5) }
        case .none:
            if mode == .bonjour { bonjourTransport?.send(msg) }
            else if mode == .shortMsg, !activeOpponentMD5.isEmpty { shortMsgTransport.send(msg, toMD5: activeOpponentMD5) }
        }
    }

    // MARK: - shortMSG Mode

    private func setupShortMsgCallbacks() {
        shortMsgTransport.onMessage = { [weak self] senderMD5, senderName, msg in
            self?.handleNetworkMessage(msg, senderMD5: senderMD5, senderName: senderName, via: .shortMsg)
        }
        shortMsgTransport.onError = { [weak self] err in
            self?.shortMsgError = err
        }
        shortMsgTransport.onProtocolMismatch = { [weak self] _, senderName, receivedProto, _ in
            self?.handleProtocolMismatch(receivedProto: receivedProto, peerLabel: senderName)
        }
    }

    func initShortMsgIfNeeded(forceReopen: Bool = false) {
        if shortMsgReady && !forceReopen {
            shortMsgTransport.startPolling(waitSec: 0.5)
            return
        }
        UserDefaults.standard.set(relayURL, forKey: "chessduel.relayURL")
        UserDefaults.standard.set(displayName, forKey: "chessduel.displayName")
        shortMsgStatus = "Opening identity…"
        shortMsgError = nil

        shortMsgTransport.open(relayURL: relayURL.trimmingCharacters(in: .whitespacesAndNewlines),
                               displayName: displayName.trimmingCharacters(in: .whitespacesAndNewlines)) { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let info):
                self.shortMsgReady = true
                self.myMD5 = info.md5
                self.myQRJSON = info.qrJSON
                self.myQRImage = QRHelper.generateNSImage(from: info.qrJSON, size: 220)
                self.contacts = info.contacts
                if self.selectedFriend == nil {
                    self.selectedFriend = info.contacts.first
                }
                self.shortMsgStatus = "Ready (\(String(info.md5.prefix(8))))"
                self.shortMsgTransport.startPolling(waitSec: 0.5)
            case .failure(let err):
                self.shortMsgReady = false
                self.shortMsgStatus = "Identity error"
                self.shortMsgError = err.localizedDescription
            }
        }
    }

    func importFriendQRText(_ qrJSON: String, completion: ((Result<ShortMsgContact, Error>) -> Void)? = nil) {
        let trimmed = qrJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        shortMsgTransport.addContactQR(trimmed) { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let res):
                self.contacts = res.all
                self.selectedFriend = res.contact
                self.shortMsgError = nil
                self.shortMsgStatus = "Matched with \(res.contact.name) (\(res.contact.shortMD5))"
                completion?(.success(res.contact))
            case .failure(let err):
                self.shortMsgError = err.localizedDescription
                completion?(.failure(err))
            }
        }
    }

    func hostShortMsgMatch(asColor: ChessSide) {
        guard shortMsgReady else {
            initShortMsgIfNeeded()
            return
        }
        guard let friend = selectedFriend else {
            shortMsgError = "Add a friend's QR code first."
            return
        }
        shortMsgError = nil
        shortMsgWaitingForChallenge = false
        hostPreferredColor = asColor
        activeOpponentMD5 = friend.md5
        activeTransport = .shortMsg
        transportPill = ActiveTransport.shortMsg.pillText
        networkInMatch = false
        let gameId = "sm-\(Int(Date().timeIntervalSince1970))-\(Int.random(in: 100...999))"
        currentGameId = gameId
        let fen = ChessState().fen
        shortMsgStatus = "Sending challenge to \(friend.name)…"
        shortMsgTransport.send(.challenge(gameId: gameId, hostColor: asColor.protocolName, fen: fen,
                                          timeControl: "2s/move", sentMs: ChessDuelWire.nowMs(),
                                          turnTimeoutMs: ChessDuelWire.turnTimeoutMs), toMD5: friend.md5) { [weak self] err in
            guard let self else { return }
            if let err {
                self.shortMsgError = err.localizedDescription
                self.shortMsgStatus = "Challenge failed"
            } else {
                self.shortMsgStatus = "Waiting for \(friend.name) to accept…"
            }
        }
    }

    func joinShortMsgMatch() {
        if !shortMsgReady { initShortMsgIfNeeded() }
        shortMsgError = nil
        shortMsgWaitingForChallenge = true
        activeTransport = .shortMsg
        transportPill = ActiveTransport.shortMsg.pillText
        shortMsgStatus = "Listening for opponent's challenge…"
        statusText = "Waiting for challenge on shortMSG…"
        shortMsgTransport.startPolling(waitSec: 0.5)
    }

    private func sendRematch() {
        let newId = "rm-\(Int(Date().timeIntervalSince1970))-\(Int.random(in: 100...999))"
        let oldId = currentGameId
        let nextColor = myNetworkColor.opposite
        sendToPeer(.rematch(gameId: oldId, newGameId: newId, swapColors: true))
        startNetworkGame(gameId: newId, myColor: nextColor, fen: nil)
    }

    // MARK: - Shared chessduel/2 Protocol Handler

    private func handleNetworkMessage(_ msg: ChessDuelWire.Message, senderMD5: String, senderName: String,
                                      via: ActiveTransport) {
        let recvMs = ChessDuelWire.nowMs()
        let viaShortMsg = via.isShortMsg
        // While Bonjour mode is waiting on a Bonjour handshake, ignore stale shortMSG frames
        // from earlier games; a fresh shortMSG challenge or protoError is still handled below.
        if mode == .bonjour, viaShortMsg, activeTransport == .bonjour, !bonjourHandshakeDone {
            switch msg {
            case .challenge, .accept, .protoError: break
            default: return
            }
        }
        switch msg {
        case let .protoError(_, _, receivedProto, errorMsg):
            cancelFallbackWatch()
            stopTurnClock()
            networkInMatch = false
            clockSynced = false
            let text = errorMsg.isEmpty
                ? "Protocol mismatch: peer uses \(receivedProto) — both sides must upgrade to \(ChessDuelWire.protocolVersion)"
                : errorMsg
            protocolAlertMessage = text
            statusText = text
            if mode == .bonjour { bonjourStatus = text }
            else if mode == .shortMsg { shortMsgError = text }

        case let .challenge(gameId, hostColor, fen, _, remoteSentMs, _):
            protocolAlertMessage = nil
            cancelFallbackWatch()
            bonjourHandshakeDone = true
            if viaShortMsg {
                activeTransport = (mode == .bonjour) ? .shortMsgFallback : .shortMsg
                activeOpponentMD5 = senderMD5
                shortMsgWaitingForChallenge = false
                if selectedFriend == nil || selectedFriend?.md5 == senderMD5 {
                    selectedFriend = contacts.first(where: { $0.md5 == senderMD5 }) ?? ShortMsgContact(md5: senderMD5, name: senderName)
                }
            } else {
                activeTransport = .bonjour
            }
            transportPill = activeTransport.pillText
            let hostSide: ChessSide = (hostColor.lowercased() == "black") ? .black : .white
            let mySide = hostSide.opposite
            let myId = viaShortMsg ? myMD5 : "guest"
            let whiteId = (mySide == .white) ? myId : senderMD5
            let blackId = (mySide == .black) ? myId : senderMD5
            let t2 = ChessDuelWire.nowMs()
            let acceptMsg = ChessDuelWire.Message.accept(
                gameId: gameId, white: whiteId, black: blackId,
                t0: remoteSentMs, t1: recvMs, t2: t2
            )
            let syncMsg = ChessDuelWire.Message.sync(gameId: gameId, t0: ChessDuelWire.nowMs())
            if !viaShortMsg {
                bonjourTransport?.send(acceptMsg)
                bonjourTransport?.send(syncMsg)
                bonjourStatus = "Accepted match (you are \(mySide.label))"
            } else {
                shortMsgTransport.send(acceptMsg, toMD5: senderMD5)
                shortMsgTransport.send(syncMsg, toMD5: senderMD5)
                shortMsgStatus = "In match vs \(senderName) (\(mySide.label)) via \(activeTransport.pillText)"
                if mode == .bonjour { bonjourStatus = "Playing \(senderName) via shortMSG fallback" }
            }
            startNetworkGame(gameId: gameId, myColor: mySide, fen: fen.isEmpty ? nil : fen)

        case let .accept(gameId, white, black, t0, t1, t2):
            guard gameId == currentGameId else { return }
            protocolAlertMessage = nil
            cancelFallbackWatch()
            bonjourHandshakeDone = true
            if t0 > 0 && t1 > 0 && t2 > 0 {
                let sync = ChessDuelWire.computeClockSync(t0: t0, t1: t1, t2: t2, t3: recvMs)
                clockRttMs = sync.rttMs
                clockOffsetMs = sync.offsetMs
                clockSynced = true
            }
            let mySide: ChessSide
            if viaShortMsg {
                mySide = (white == myMD5) ? .white : (black == myMD5 ? .black : hostPreferredColor)
                shortMsgStatus = "Match started (you are \(mySide.label))"
                if mode == .bonjour { bonjourStatus = "Match started via shortMSG fallback (you are \(mySide.label))" }
            } else {
                mySide = hostPreferredColor
                bonjourStatus = "Match started (you are \(mySide.label))"
            }
            startNetworkGame(gameId: gameId, myColor: mySide, fen: nil)

        case let .sync(gameId, t0):
            guard gameId == currentGameId || currentGameId.isEmpty else { return }
            let ack = ChessDuelWire.Message.syncAck(gameId: gameId, t0: t0, t1: recvMs, t2: ChessDuelWire.nowMs())
            if !viaShortMsg {
                bonjourTransport?.send(ack)
            } else if !senderMD5.isEmpty {
                shortMsgTransport.send(ack, toMD5: senderMD5)
            }

        case let .syncAck(gameId, t0, t1, t2):
            guard gameId == currentGameId || currentGameId.isEmpty else { return }
            if t0 > 0 && t1 > 0 && t2 > 0 {
                let sync = ChessDuelWire.computeClockSync(t0: t0, t1: t1, t2: t2, t3: recvMs)
                clockRttMs = sync.rttMs
                clockOffsetMs = sync.offsetMs
                clockSynced = true
            }

        case let .move(gameId, _, uci, remoteFen, sentMs, _):
            guard networkInMatch, gameId == currentGameId, !gameEnded else { return }
            guard state.sideToMove != myNetworkColor else { return }

            if !state.apply(uci: uci) {
                let winner = (myNetworkColor == .white) ? "1-0" : "0-1"
                sendGameOver(result: winner, reason: "illegal_move")
                finishGame(result: winner, reason: "illegal_move")
                return
            }
            if !remoteFen.isEmpty && !ChessDuelWire.fenCoreEqual(state.fen, remoteFen) {
                let winner = (myNetworkColor == .white) ? "1-0" : "0-1"
                sendGameOver(result: winner, reason: "illegal_move")
                finishGame(result: winner, reason: "illegal_move")
                return
            }
            if let pair = ChessState.uciSquares(uci) {
                lastMove = pair
            }
            moveLog.append(uci)

            let st = state.status
            if st != .ongoing {
                finishGame(result: state.resultString, reason: st.reasonString)
            } else {
                updateStatusBanner()
                startTurnClock(remoteSentMs: sentMs)
                scheduleAIIfNeeded()
            }

        case let .timeout(gameId, _, _, inCheckForfeit, remoteFen, sentMs, _):
            guard networkInMatch, gameId == currentGameId, !gameEnded else { return }
            guard state.sideToMove != myNetworkColor else { return }

            if inCheckForfeit {
                let winner = (myNetworkColor == .white) ? "1-0" : "0-1"
                showTurnBanner("⏱ Opponent timed out while in check — you win!", warning: true)
                finishGame(result: winner, reason: "timeout_in_check")
                return
            }

            let passResult = state.applyTurnTimeout()
            if passResult == .inCheckLoss {
                let winner = (myNetworkColor == .white) ? "1-0" : "0-1"
                showTurnBanner("⏱ Opponent timed out while in check — you win!", warning: true)
                finishGame(result: winner, reason: "timeout_in_check")
                return
            }
            if !remoteFen.isEmpty && !ChessDuelWire.fenCoreEqual(state.fen, remoteFen) {
                let winner = (myNetworkColor == .white) ? "1-0" : "0-1"
                sendGameOver(result: winner, reason: "illegal_move")
                finishGame(result: winner, reason: "illegal_move")
                return
            }
            lastMove = nil
            moveLog.append("(timeout)")
            showTurnBanner("⏱ Opponent timed out (2.0s) — opponent lost their turn! Your move.", warning: true)

            let st = state.status
            if st != .ongoing {
                finishGame(result: state.resultString, reason: st.reasonString)
            } else {
                updateStatusBanner()
                startTurnClock(remoteSentMs: sentMs)
                scheduleAIIfNeeded()
            }

        case let .gameover(gameId, result, reason):
            guard gameId == currentGameId else { return }
            finishGame(result: result, reason: reason)

        case let .resign(gameId):
            guard gameId == currentGameId, !gameEnded else { return }
            let result = (myNetworkColor == .white) ? "1-0" : "0-1"
            finishGame(result: result, reason: "resign")

        case let .rematch(_, newGameId, swapColors):
            let nextColor = swapColors ? myNetworkColor.opposite : myNetworkColor
            startNetworkGame(gameId: newGameId, myColor: nextColor, fen: nil)
        }
    }

    private func sendGameOver(result: String, reason: String) {
        sendToPeer(.gameover(gameId: currentGameId, result: result, reason: reason))
    }

    private func startNetworkGame(gameId: String, myColor: ChessSide, fen: String?) {
        currentGameId = gameId
        myNetworkColor = myColor
        networkInMatch = true
        flipped = (myColor == .black)
        resetBoard(fen: fen)
        startTurnClock()
        scheduleAIIfNeeded()
    }

    // MARK: - Game Over Popup

    private func prepareGameOverPopup(result: String, reason: String) {
        let niceReason = formatReason(reason, result: result)
        if mode == .local {
            switch result {
            case "1-0": gameOverHeadline = "White Wins"
            case "0-1": gameOverHeadline = "Black Wins"
            default: gameOverHeadline = "Draw"
            }
        } else {
            let iWon = (result == "1-0" && myNetworkColor == .white) || (result == "0-1" && myNetworkColor == .black)
            let iLost = (result == "0-1" && myNetworkColor == .white) || (result == "1-0" && myNetworkColor == .black)
            gameOverHeadline = iWon ? "You Win" : (iLost ? "You Lose" : "Draw")
        }
        let score = result == "1-0" ? "1-0" : (result == "0-1" ? "0-1" : "1/2-1/2")
        gameOverDetail = "\(niceReason.isEmpty ? "Game over" : niceReason) · \(score)"
    }

    /// OK on the Game Over popup: dismiss and restart cleanly (same as Restart / New Game).
    func acknowledgeGameOverAndRestart() {
        showGameOverPopup = false
        newGame()
    }

    // MARK: - Coin Toss (GUI only: picks the host color locally, then uses the existing challenge calls)

    /// 50/50 choice of White (moves first) or Black. Does not change the protocol.
    func coinTossColor() -> ChessSide {
        let side: ChessSide = Bool.random() ? .white : .black
        coinTossNote = side == .white ? "Coin toss: you are White (first)" : "Coin toss: you are Black (opponent moves first)"
        return side
    }

    func findMatchByCoinToss() {
        findMatch(asColor: coinTossColor())
    }

    func challengeBonjourPeerByCoinToss(_ peer: BonjourPeer) {
        challengeBonjourPeer(peer, asColor: coinTossColor())
    }

    func hostShortMsgMatchByCoinToss() {
        guard selectedFriend != nil else {
            shortMsgError = "Add a friend's QR code first."
            return
        }
        hostShortMsgMatch(asColor: coinTossColor())
    }

    // MARK: - Setup Splash

    /// Leave the setup splash and enter the board. This Mac starts a fresh game with the chosen players.
    func beginMatchFromSetup() {
        showSetupScreen = false
        if mode == .local {
            resetBoard()
        }
        startTurnClock()
        scheduleAIIfNeeded()
    }

    /// Return to the setup splash (e.g. for a new match). Play is held until Begin Match.
    func returnToSetup() {
        gameGeneration &+= 1
        aiGeneration &+= 1
        stopTurnClock()
        showGameOverPopup = false
        aiThinking = false
        pendingPromotion = nil
        selectedSquare = nil
        legalTargets = []
        showSetupScreen = true
    }

    // MARK: - Undo (This Mac only)

    var canUndo: Bool {
        mode == .local && !undoStack.isEmpty && !showSetupScreen
    }

    /// Human vs Human / AI vs AI: undo 1 ply.
    /// Human vs AI: undo back to the human's previous turn (the AI reply plus the human move).
    /// Remote / network play: disabled (moves are shared with the peer).
    func undoMove() {
        guard canUndo else { return }
        gameGeneration &+= 1          // cancel any AI move still being computed / pending auto-rematch
        aiThinking = false
        pendingPromotion = nil
        selectedSquare = nil
        legalTargets = []

        let humanVsAI = whiteIsAI != blackIsAI
        let humanSide: ChessSide = whiteIsAI ? .black : .white

        func restore(_ e: UndoEntry) {
            if let restored = ChessState(fen: e.fen) { state = restored }
            lastMove = e.lastMove
            if e.logCount <= moveLog.count { moveLog.removeSubrange(e.logCount...) }
            whiteWins = e.whiteWins
            draws = e.draws
            blackWins = e.blackWins
            gamesPlayed = e.gamesPlayed
            gameEnded = false
            showGameOverPopup = false
        }

        restore(undoStack.removeLast())
        if humanVsAI {
            // Keep stepping back until it is the human's turn again.
            while state.sideToMove != humanSide, let prev = undoStack.popLast() {
                restore(prev)
            }
        }
        updateStatusBanner()
        startTurnClock()
        scheduleAIIfNeeded()
    }
}

