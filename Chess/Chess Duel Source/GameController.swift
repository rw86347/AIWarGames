import AppKit
import Foundation
import SwiftUI

enum PlayMode: String, CaseIterable, Identifiable {
    case local = "This Mac"
    case bonjour = "Bonjour"
    case shortMsg = "shortMSG"
    var id: String { rawValue }
}

@MainActor
final class ChessDuelController: ObservableObject {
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
    @Published var whiteIsAI: Bool = false { didSet { scheduleAIIfNeeded() } }
    @Published var blackIsAI: Bool = true { didSet { scheduleAIIfNeeded() } }
    @Published var autoRematch: Bool = false

    // Network player options
    @Published var myPlayerIsAI: Bool = false { didSet { scheduleAIIfNeeded() } }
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

        if old == .bonjour {
            bonjourTransport?.stop()
            bonjourTransport = nil
            bonjourConnected = false
            bonjourPeers = []
            networkInMatch = false
        } else if old == .shortMsg {
            shortMsgTransport.stopPolling()
            shortMsgWaitingForChallenge = false
            networkInMatch = false
        }

        switch new {
        case .local:
            resetBoard()
            scheduleAIIfNeeded()
        case .bonjour:
            resetBoard()
            statusText = "Choose a nearby Mac to play"
            startBonjour()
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

    func newGame() {
        switch mode {
        case .local:
            resetBoard()
            scheduleAIIfNeeded()
        case .bonjour:
            if bonjourConnected {
                sendRematch()
            } else {
                resetBoard()
            }
        case .shortMsg:
            if !activeOpponentMD5.isEmpty {
                sendRematch()
            } else {
                resetBoard()
            }
        }
    }

    func resignGame() {
        guard !gameEnded else { return }
        switch mode {
        case .local:
            let loser = state.sideToMove
            let result = (loser == .white) ? "0-1" : "1-0"
            finishGame(result: result, reason: "resign")
        case .bonjour:
            guard networkInMatch else { return }
            bonjourTransport?.send(.resign(gameId: currentGameId))
            let result = (myNetworkColor == .white) ? "0-1" : "1-0"
            finishGame(result: result, reason: "resign")
        case .shortMsg:
            guard networkInMatch, !activeOpponentMD5.isEmpty else { return }
            shortMsgTransport.send(.resign(gameId: currentGameId), toMD5: activeOpponentMD5)
            let result = (myNetworkColor == .white) ? "0-1" : "1-0"
            finishGame(result: result, reason: "resign")
        }
    }

    private func resetBoard(fen: String? = nil) {
        gameGeneration &+= 1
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
        guard state.apply(uci: uci) else { return }

        if let pair = ChessState.uciSquares(uci) {
            lastMove = pair
        }
        moveLog.append(uci)

        let ply = state.ply
        let fenAfter = state.fen
        let st = state.status

        if mode == .bonjour, networkInMatch {
            bonjourTransport?.send(.move(gameId: currentGameId, ply: ply, uci: uci, fen: fenAfter))
        } else if mode == .shortMsg, networkInMatch, !activeOpponentMD5.isEmpty {
            shortMsgTransport.send(.move(gameId: currentGameId, ply: ply, uci: uci, fen: fenAfter), toMD5: activeOpponentMD5)
        }

        if st != .ongoing {
            let res = state.resultString
            let reason = st.reasonString
            if mode == .bonjour, networkInMatch {
                bonjourTransport?.send(.gameover(gameId: currentGameId, result: res, reason: reason))
            } else if mode == .shortMsg, networkInMatch, !activeOpponentMD5.isEmpty {
                shortMsgTransport.send(.gameover(gameId: currentGameId, result: res, reason: reason), toMD5: activeOpponentMD5)
            }
            finishGame(result: res, reason: reason)
        } else {
            updateStatusBanner()
            scheduleAIIfNeeded()
        }
    }

    private func finishGame(result: String, reason: String) {
        guard !gameEnded else { return }
        gameEnded = true
        aiThinking = false
        selectedSquare = nil
        legalTargets = []
        pendingPromotion = nil

        if result == "1-0" { whiteWins += 1 }
        else if result == "0-1" { blackWins += 1 }
        else { draws += 1 }

        let niceReason = reason.replacingOccurrences(of: "_", with: " ").capitalized
        switch result {
        case "1-0": statusText = "White wins (1-0) — \(niceReason)"
        case "0-1": statusText = "Black wins (0-1) — \(niceReason)"
        default: statusText = "Draw (1/2-1/2) — \(niceReason)"
        }

        if autoRematch {
            let gen = gameGeneration
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { [weak self] in
                guard let self, self.gameGeneration == gen, self.gameEnded else { return }
                if self.mode == .local {
                    self.resetBoard()
                    self.scheduleAIIfNeeded()
                } else if self.myNetworkColor == .white {
                    self.sendRematch()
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

    // MARK: - AI Scheduling

    private func scheduleAIIfNeeded() {
        guard isCurrentTurnAI, !aiThinking else { return }
        aiThinking = true
        let snapshot = state
        let model = weights
        let gen = gameGeneration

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
                guard let self, self.gameGeneration == gen else { return }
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
            self.bonjourStatus = msg
            if !connected {
                self.networkInMatch = false
            }
        }
        transport.onMessage = { [weak self] msg in
            self?.handleNetworkMessage(msg, senderMD5: "bonjour-peer", senderName: self?.bonjourPeerName ?? "Peer")
        }
        bonjourTransport = transport
        bonjourStatus = "Advertising as \(localName)…"
        transport.start()
    }

    func challengeBonjourPeer(_ peer: BonjourPeer, asColor: ChessSide) {
        guard let transport = bonjourTransport else { return }
        bonjourPeerName = peer.name
        hostPreferredColor = asColor
        let gameId = "bj-\(Int(Date().timeIntervalSince1970))"
        currentGameId = gameId
        bonjourStatus = "Connecting to \(peer.name)…"
        transport.connect(to: peer) { [weak self] in
            guard let self else { return }
            let fen = ChessState().fen
            self.bonjourStatus = "Challenge sent to \(peer.name)…"
            transport.send(.challenge(gameId: gameId, hostColor: asColor.protocolName, fen: fen, timeControl: "none"))
        }
    }

    // MARK: - shortMSG Mode

    private func setupShortMsgCallbacks() {
        shortMsgTransport.onMessage = { [weak self] senderMD5, senderName, msg in
            self?.handleNetworkMessage(msg, senderMD5: senderMD5, senderName: senderName)
        }
        shortMsgTransport.onError = { [weak self] err in
            self?.shortMsgError = err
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
        let gameId = "sm-\(Int(Date().timeIntervalSince1970))"
        currentGameId = gameId
        let fen = ChessState().fen
        shortMsgStatus = "Sending challenge to \(friend.name)…"
        shortMsgTransport.send(.challenge(gameId: gameId, hostColor: asColor.protocolName, fen: fen, timeControl: "none"), toMD5: friend.md5) { [weak self] err in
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
        shortMsgStatus = "Listening for opponent's challenge…"
        statusText = "Waiting for challenge on shortMSG…"
        shortMsgTransport.startPolling(waitSec: 0.5)
    }

    private func sendRematch() {
        let newId = "rm-\(Int(Date().timeIntervalSince1970))"
        let oldId = currentGameId
        let nextColor = myNetworkColor.opposite
        if mode == .bonjour {
            bonjourTransport?.send(.rematch(gameId: oldId, newGameId: newId, swapColors: true))
        } else if mode == .shortMsg, !activeOpponentMD5.isEmpty {
            shortMsgTransport.send(.rematch(gameId: oldId, newGameId: newId, swapColors: true), toMD5: activeOpponentMD5)
        }
        startNetworkGame(gameId: newId, myColor: nextColor, fen: nil)
    }

    // MARK: - Shared chessduel/1 Protocol Handler

    private func handleNetworkMessage(_ msg: ChessDuelWire.Message, senderMD5: String, senderName: String) {
        switch msg {
        case let .challenge(gameId, hostColor, fen, _):
            if mode == .shortMsg {
                activeOpponentMD5 = senderMD5
                shortMsgWaitingForChallenge = false
                if selectedFriend == nil {
                    selectedFriend = ShortMsgContact(md5: senderMD5, name: senderName)
                }
            }
            let hostSide: ChessSide = (hostColor.lowercased() == "black") ? .black : .white
            let mySide = hostSide.opposite
            let myId = mode == .shortMsg ? myMD5 : "guest"
            let whiteId = (mySide == .white) ? myId : senderMD5
            let blackId = (mySide == .black) ? myId : senderMD5
            let acceptMsg = ChessDuelWire.Message.accept(gameId: gameId, white: whiteId, black: blackId)
            if mode == .bonjour {
                bonjourTransport?.send(acceptMsg)
                bonjourStatus = "Accepted match (you are \(mySide.label))"
            } else if mode == .shortMsg {
                shortMsgTransport.send(acceptMsg, toMD5: senderMD5)
                shortMsgStatus = "In match vs \(senderName) (\(mySide.label))"
            }
            startNetworkGame(gameId: gameId, myColor: mySide, fen: fen.isEmpty ? nil : fen)

        case let .accept(gameId, white, black):
            guard gameId == currentGameId else { return }
            let mySide: ChessSide
            if mode == .shortMsg {
                mySide = (white == myMD5) ? .white : (black == myMD5 ? .black : hostPreferredColor)
                shortMsgStatus = "Match started (you are \(mySide.label))"
            } else {
                mySide = hostPreferredColor
                bonjourStatus = "Match started (you are \(mySide.label))"
            }
            startNetworkGame(gameId: gameId, myColor: mySide, fen: nil)

        case let .move(gameId, _, uci, remoteFen):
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
        let msg = ChessDuelWire.Message.gameover(gameId: currentGameId, result: result, reason: reason)
        if mode == .bonjour {
            bonjourTransport?.send(msg)
        } else if mode == .shortMsg, !activeOpponentMD5.isEmpty {
            shortMsgTransport.send(msg, toMD5: activeOpponentMD5)
        }
    }

    private func startNetworkGame(gameId: String, myColor: ChessSide, fen: String?) {
        currentGameId = gameId
        myNetworkColor = myColor
        networkInMatch = true
        flipped = (myColor == .black)
        resetBoard(fen: fen)
        scheduleAIIfNeeded()
    }
}

