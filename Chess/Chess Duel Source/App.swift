import AppKit
import SwiftUI
import UniformTypeIdentifiers

@main
struct ChessDuelApp: App {
    @StateObject private var controller: ChessDuelController

    init() {
        // Always boot on the setup splash (who / how we are playing, QR exchange).
        ChessDuelLaunch.startOnSetupScreen = true
        _controller = StateObject(wrappedValue: ChessDuelController())
    }

    var body: some Scene {
        WindowGroup("Chess Duel") {
            ContentView(controller: controller)
                .frame(width: 920, height: 600)
        }
        .windowResizability(.contentSize)
    }
}

struct ContentView: View {
    @ObservedObject var controller: ChessDuelController

    var body: some View {
        Group {
            if controller.showSetupScreen {
                SetupSplashView(controller: controller)
            } else {
                boardScreen
            }
        }
        .frame(width: 920, height: 600)
    }

    private var boardScreen: some View {
        HStack(spacing: 14) {
            // Left: Status bar + Timeout/Protocol Banners + Chess Board
            VStack(spacing: 6) {
                boardHeaderBar
                if let protoErr = controller.protocolAlertMessage {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundColor(.white)
                        Text(protoErr)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.white)
                            .lineLimit(2)
                        Spacer()
                        Button("Dismiss") { controller.dismissProtocolAlert() }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(RoundedRectangle(cornerRadius: 6).fill(Color.red.opacity(0.88)))
                } else if !controller.turnBannerText.isEmpty {
                    HStack(spacing: 6) {
                        Text(controller.turnBannerText)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.white)
                            .lineLimit(2)
                        Spacer()
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(RoundedRectangle(cornerRadius: 6).fill(controller.turnBannerIsWarning ? Color.orange.opacity(0.92) : Color.blue.opacity(0.85)))
                }
                ChessBoardView(controller: controller)
                    .frame(width: 504, height: 504)
            }
            .padding(.leading, 14)
            .padding(.vertical, 12)

            Divider()

            // Right: Mode, Network, Weights, Score & Move Log
            VStack(alignment: .leading, spacing: 10) {
                Picker("Mode", selection: $controller.mode) {
                    ForEach(PlayMode.allCases) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                HStack(spacing: 6) {
                    Image(systemName: controller.clockSynced ? "clock.badge.checkmark" : "network")
                        .font(.system(size: 10))
                        .foregroundColor(controller.clockSynced ? .green : .secondary)
                    Text(controller.protocolStatusBadge)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundColor(controller.clockSynced ? .green : .secondary)
                    Spacer()
                    Text("2.0s/move")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(.secondary)
                }

                modePanel

                Divider()

                weightsPanel

                Divider()

                scoreAndMovesPanel
            }
            .frame(width: 356, alignment: .topLeading)
            .padding(.trailing, 14)
            .padding(.vertical, 12)
        }
        .background(Color(NSColor.windowBackgroundColor))
        .overlay {
            if controller.showGameOverPopup {
                GameOverPopup(controller: controller)
            }
        }
        .sheet(isPresented: $controller.showQRSheet) {
            QRCodeSheet(controller: controller)
        }
    }

    // MARK: - Board Header

    /// Peer modes before a match is connected: say clearly that we are waiting, not that play started.
    private var headerStatusText: String {
        if controller.mode != .local && !controller.networkInMatch && !controller.gameEnded {
            if controller.mode == .shortMsg && controller.shortMsgWaitingForChallenge {
                return "Waiting for opponent's challenge…"
            }
            return "Waiting for opponent…"
        }
        return controller.statusText
    }

    private var boardHeaderBar: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(controller.gameEnded ? Color.orange : (controller.state.sideToMove == .white ? Color.white : Color.black))
                .overlay(Circle().stroke(Color.secondary.opacity(0.6), lineWidth: 1))
                .frame(width: 12, height: 12)

            Text(headerStatusText)
                .font(.system(size: 12, weight: .semibold))
                .lineLimit(2)
                .minimumScaleFactor(0.8)
                .fixedSize(horizontal: false, vertical: true)
                .layoutPriority(1)
                .help(headerStatusText)

            if !controller.transportPill.isEmpty, controller.mode != .local {
                Text(controller.transportPill)
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(controller.activeTransport == .bonjour ? Color.blue.opacity(0.18) : Color.purple.opacity(0.18)))
                    .foregroundColor(controller.activeTransport == .bonjour ? Color.blue : Color.purple)
                    .lineLimit(1)
            }

            Spacer()

            if controller.turnClockActive && !controller.gameEnded {
                let rem = controller.turnTimeRemaining
                let clockColor: Color = rem <= 0.4 ? .red : (rem <= 0.8 ? .orange : .primary)
                Text(String(format: "⏱ %.1fs", rem))
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(clockColor.opacity(rem <= 0.8 ? 0.18 : 0.10)))
                    .foregroundColor(clockColor)
                    .fixedSize()
                    .help("2.0s per-move clock — expire to lose your turn (or lose immediately if in check)")
            }

            Text("Move \(controller.state.fullmove)")
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(.secondary)
                .fixedSize()

            Button {
                controller.flipped.toggle()
            } label: {
                Image(systemName: "arrow.up.arrow.down")
            }
            .help("Flip Board")
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button {
                controller.undoMove()
            } label: {
                Image(systemName: "arrow.uturn.backward")
            }
            .accessibilityLabel("Undo")
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(!controller.canUndo)
            .help(controller.mode == .local
                  ? "Undo: back to your previous turn (Human vs AI) or one move (Human vs Human)"
                  : "Undo is only available for games on This Mac")

            Button {
                controller.returnToSetup()
            } label: {
                Image(systemName: "person.2")
            }
            .accessibilityLabel("Setup")
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help("Back to Match Setup (who / how we are playing)")

            Button {
                controller.newGame()
            } label: {
                Image(systemName: "arrow.counterclockwise")
            }
            .accessibilityLabel("Restart")
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .help("Restart / New Game (works in every mode)")

            Button("Resign") {
                controller.resignGame()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(controller.gameEnded || (controller.mode != .local && !controller.networkInMatch))
        }
        .frame(width: 504)
    }

    // MARK: - Mode Panels

    @ViewBuilder
    private var modePanel: some View {
        switch controller.mode {
        case .local:
            VStack(alignment: .leading, spacing: 8) {
                Text("Play on This Mac")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.secondary)
                HStack(spacing: 16) {
                    Toggle("White is AI", isOn: $controller.whiteIsAI)
                    Toggle("Black is AI", isOn: $controller.blackIsAI)
                }
                .toggleStyle(.checkbox)
                .font(.system(size: 12))

                Toggle("Auto-rematch", isOn: $controller.autoRematch)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 12))

                Text("Defaults to AI vs AI with auto-restart. Human vs Human, Human vs AI, or AI vs AI using the shared FIDE rules engine.")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

        case .bonjour:
            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("Local Bonjour (_chessduel._tcp)")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(.secondary)
                    Spacer()
                    Circle()
                        .fill(controller.bonjourConnected ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                }

                networkPlayerRow

                HStack(spacing: 8) {
                    Button("Coin Toss") { controller.findMatchByCoinToss() }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .help("Randomly pick White or Black, then find a match")
                    Button("Find Match (W)") { controller.coinTossNote = ""; controller.findMatch(asColor: .white) }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Button("Find Match (B)") { controller.coinTossNote = ""; controller.findMatch(asColor: .black) }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Toggle("Fallback to shortMSG", isOn: $controller.autoFallbackToShortMsg)
                        .toggleStyle(.checkbox)
                        .font(.system(size: 11))
                }

                if !controller.coinTossNote.isEmpty {
                    Text(controller.coinTossNote)
                        .font(.system(size: 11, weight: .semibold))
                        .lineLimit(1)
                }

                Text(controller.bonjourStatus)
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                ScrollView {
                    VStack(spacing: 4) {
                        if controller.bonjourPeers.isEmpty {
                            Text("Searching for nearby Macs running Chess Duel…")
                                .font(.system(size: 11))
                                .foregroundColor(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.vertical, 8)
                        } else {
                            ForEach(controller.bonjourPeers) { peer in
                                HStack(spacing: 6) {
                                    Image(systemName: "desktopcomputer")
                                        .foregroundColor(.accentColor)
                                    Text(peer.name)
                                        .font(.system(size: 12, weight: .medium))
                                        .lineLimit(1)
                                    Spacer()
                                    Button("Coin Toss") {
                                        controller.challengeBonjourPeerByCoinToss(peer)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                                    Button("Play W") {
                                        controller.coinTossNote = ""
                                        controller.challengeBonjourPeer(peer, asColor: .white)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                                    Button("Play B") {
                                        controller.coinTossNote = ""
                                        controller.challengeBonjourPeer(peer, asColor: .black)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                                }
                                .padding(.horizontal, 6)
                                .padding(.vertical, 4)
                                .background(Color.secondary.opacity(0.08))
                                .cornerRadius(6)
                            }
                        }
                    }
                }
                .frame(height: 70)
            }

        case .shortMsg:
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("shortMSG Encrypted Internet")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(.secondary)
                    Spacer()
                    Circle()
                        .fill(controller.shortMsgReady ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                }

                HStack(spacing: 6) {
                    TextField("Relay URL", text: $controller.relayURL)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11, design: .monospaced))
                    TextField("Name", text: $controller.displayName)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11))
                        .frame(width: 88)
                    Button("Apply") {
                        controller.initShortMsgIfNeeded(forceReopen: true)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                HStack(spacing: 8) {
                    Button {
                        if !controller.shortMsgReady {
                            controller.initShortMsgIfNeeded()
                        }
                        controller.showQRSheet = true
                    } label: {
                        Label("QR Code Exchange…", systemImage: "qrcode")
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)

                    if let friend = controller.selectedFriend {
                        Text("Friend: \(friend.name) (\(friend.shortMD5))")
                            .font(.system(size: 11))
                            .lineLimit(1)
                            .truncationMode(.tail)
                            .foregroundColor(.secondary)
                    } else {
                        Text("No friend paired")
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                    }
                }

                networkPlayerRow

                HStack(spacing: 6) {
                    Button("Coin Toss") {
                        controller.hostShortMsgMatchByCoinToss()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(controller.selectedFriend == nil)
                    .help("Randomly pick White or Black, then host")

                    Button("Host White") {
                        controller.coinTossNote = ""
                        controller.hostShortMsgMatch(asColor: .white)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(controller.selectedFriend == nil)

                    Button("Host Black") {
                        controller.coinTossNote = ""
                        controller.hostShortMsgMatch(asColor: .black)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(controller.selectedFriend == nil)

                    Button("Join (Wait)") {
                        controller.joinShortMsgMatch()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                if !controller.coinTossNote.isEmpty {
                    Text(controller.coinTossNote)
                        .font(.system(size: 11, weight: .semibold))
                        .lineLimit(1)
                }

                Text(controller.shortMsgStatus)
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                if let err = controller.shortMsgError {
                    Text(err)
                        .font(.system(size: 10))
                        .foregroundColor(.red)
                        .lineLimit(2)
                }
            }
        }
    }

    private var networkPlayerRow: some View {
        HStack(spacing: 10) {
            Text("My Player:")
                .font(.system(size: 11))
                .foregroundColor(.secondary)
            Picker("", selection: $controller.myPlayerIsAI) {
                Text("Human").tag(false)
                Text("AI").tag(true)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 120)

            Toggle("Auto-rematch", isOn: $controller.autoRematch)
                .toggleStyle(.checkbox)
                .font(.system(size: 11))
        }
    }

    // MARK: - AI Weights Panel

    private var weightsPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("AI Weights")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer()
                if controller.aiThinking {
                    ProgressView()
                        .scaleEffect(0.55)
                        .frame(width: 12, height: 12)
                }
                Text("\(controller.weightsGamesTrained) games")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.secondary)
            }

            HStack(spacing: 6) {
                Text(controller.weightsFileName)
                    .font(.system(size: 11, design: .monospaced))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Button("Load Weights (.json)") {
                    controller.openWeightsPanel()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button("Reload") {
                    controller.reloadWeights()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }

            if let err = controller.weightsError {
                Text(err)
                    .font(.system(size: 10))
                    .foregroundColor(.red)
                    .lineLimit(2)
            }
        }
    }

    // MARK: - Score & Move Log

    private var scoreAndMovesPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 12) {
                Text("Score")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer()
                Text("W \(controller.whiteWins)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                Text("D \(controller.draws)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundColor(.secondary)
                Text("B \(controller.blackWins)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
            }

            ScrollViewReader { proxy in
                ScrollView {
                    Text(formattedMoveLog)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.primary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .id("moves_bottom")
                }
                .frame(maxHeight: .infinity)
                .padding(6)
                .background(Color.secondary.opacity(0.07))
                .cornerRadius(6)
                .onChange(of: controller.moveLog.count) { _ in
                    proxy.scrollTo("moves_bottom", anchor: .bottom)
                }
            }
        }
    }

    private var formattedMoveLog: String {
        if controller.moveLog.isEmpty {
            return "No moves yet."
        }
        var lines: [String] = []
        var i = 0
        while i < controller.moveLog.count {
            let num = (i / 2) + 1
            let rawW = controller.moveLog[i]
            let rawB = (i + 1 < controller.moveLog.count) ? controller.moveLog[i + 1] : ""
            let w = (rawW == "(timeout)") ? "(timeout — lost turn)" : rawW
            let b = (rawB == "(timeout)") ? "(timeout — lost turn)" : rawB
            lines.append("\(num). \(w) \(b)")
            i += 2
        }
        return lines.joined(separator: "   ")
    }
}

// MARK: - Chess Board View

struct ChessBoardView: View {
    @ObservedObject var controller: ChessDuelController

    private let lightSquare = Color(red: 0.92, green: 0.85, blue: 0.72)
    private let darkSquare = Color(red: 0.65, green: 0.46, blue: 0.30)
    private let lastMoveTint = Color(red: 0.95, green: 0.82, blue: 0.25, opacity: 0.46)
    private let selectedTint = Color(red: 0.22, green: 0.68, blue: 0.92, opacity: 0.48)
    private let checkTint = Color(red: 0.92, green: 0.18, blue: 0.18, opacity: 0.58)

    var body: some View {
        let checkedKingSq: Int? = controller.state.inCheck(controller.state.sideToMove)
            ? controller.state.kingSquare(controller.state.sideToMove)
            : nil

        ZStack {
            VStack(spacing: 0) {
                ForEach(0..<8, id: \.self) { row in
                    let rank = controller.flipped ? row : (7 - row)
                    HStack(spacing: 0) {
                        ForEach(0..<8, id: \.self) { col in
                            let file = controller.flipped ? (7 - col) : col
                            let sq = rank * 8 + file
                            let isLight = ((rank + file) & 1) == 1
                            let piece = controller.state.piece(at: sq)
                            let isSelected = (controller.selectedSquare == sq)
                            let isLegal = controller.legalTargets.contains(sq)
                            let isLast = (controller.lastMove?.from == sq || controller.lastMove?.to == sq)
                            let isCheck = (checkedKingSq == sq)

                            ZStack {
                                Rectangle()
                                    .fill(isLight ? lightSquare : darkSquare)

                                if isLast {
                                    Rectangle().fill(lastMoveTint)
                                }
                                if isSelected {
                                    Rectangle().fill(selectedTint)
                                }
                                if isCheck {
                                    Rectangle().fill(checkTint)
                                }

                                // Rank label on left edge
                                if col == 0 {
                                    Text("\(rank + 1)")
                                        .font(.system(size: 10, weight: .bold, design: .rounded))
                                        .foregroundColor(isLight ? darkSquare : lightSquare)
                                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                                        .padding(3)
                                }
                                // File label on bottom edge
                                if row == 7 {
                                    Text(String(UnicodeScalar(97 + file)!))
                                        .font(.system(size: 10, weight: .bold, design: .rounded))
                                        .foregroundColor(isLight ? darkSquare : lightSquare)
                                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
                                        .padding(3)
                                }

                                // Piece
                                if !piece.isEmpty {
                                    ChessPieceView(piece: piece)
                                        .padding(4)
                                }

                                // Legal destination indicator
                                if isLegal {
                                    if piece.isEmpty {
                                        Circle()
                                            .fill(Color.black.opacity(0.24))
                                            .frame(width: 16, height: 16)
                                    } else {
                                        Circle()
                                            .stroke(Color.black.opacity(0.32), lineWidth: 5)
                                            .padding(4)
                                    }
                                }
                            }
                            .frame(width: 63, height: 63)
                            .contentShape(Rectangle())
                            .onTapGesture {
                                controller.squareTapped(sq)
                            }
                        }
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color(red: 0.35, green: 0.24, blue: 0.16), lineWidth: 2)
            )

            // Promotion Picker Overlay
            if controller.pendingPromotion != nil {
                Color.black.opacity(0.45)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                VStack(spacing: 10) {
                    Text("Promote Pawn")
                        .font(.system(size: 14, weight: .semibold))
                    HStack(spacing: 10) {
                        let isWhite = (controller.state.sideToMove == .white)
                        let choices: [(String, Int32)] = isWhite
                            ? [("q", 5), ("r", 4), ("b", 3), ("n", 2)]
                            : [("q", 11), ("r", 10), ("b", 9), ("n", 8)]
                        ForEach(choices, id: \.0) { code, raw in
                            Button {
                                controller.completePromotion(choice: code)
                            } label: {
                                ChessPieceView(piece: ChessPiece(raw: raw))
                                    .frame(width: 48, height: 48)
                                    .padding(4)
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                    Button("Cancel") {
                        controller.cancelPromotion()
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 12))
                    .foregroundColor(.secondary)
                }
                .padding(16)
                .background(Color(NSColor.windowBackgroundColor))
                .cornerRadius(10)
                .shadow(radius: 12)
            }
        }
    }
}

// MARK: - QR Code Exchange Sheet

struct QRCodeSheet: View {
    @ObservedObject var controller: ChessDuelController
    @Environment(\.dismiss) private var dismiss

    @State private var qrInputText: String = ""
    @State private var statusBanner: String = ""
    @State private var isError: Bool = false

    var body: some View {
        VStack(spacing: 14) {
            HStack {
                Text("shortMSG QR Code Exchange")
                    .font(.system(size: 15, weight: .semibold))
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }

            HStack(alignment: .top, spacing: 18) {
                // Left: My QR Code
                VStack(spacing: 8) {
                    Text("My QR Code")
                        .font(.system(size: 13, weight: .semibold))

                    if let img = controller.myQRImage {
                        Image(nsImage: img)
                            .interpolation(.none)
                            .resizable()
                            .scaledToFit()
                            .frame(width: 210, height: 210)
                            .background(Color.white)
                            .cornerRadius(8)
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.secondary.opacity(0.3)))
                    } else {
                        RoundedRectangle(cornerRadius: 8)
                            .fill(Color.secondary.opacity(0.1))
                            .frame(width: 210, height: 210)
                            .overlay(Text("Initializing…").font(.system(size: 12)).foregroundColor(.secondary))
                    }

                    Text("ID: \(controller.myMD5.isEmpty ? "—" : String(controller.myMD5.prefix(12)))")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary)

                    HStack(spacing: 8) {
                        Button("Copy QR Text") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(controller.myQRJSON, forType: .string)
                            statusBanner = "Copied your Contact QR JSON to clipboard."
                            isError = false
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(controller.myQRJSON.isEmpty)

                        Button("Save QR PNG…") {
                            saveMyQRPNG()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(controller.myQRJSON.isEmpty)
                    }
                }
                .frame(width: 250)

                Divider()

                // Right: Friend's QR Code
                VStack(alignment: .leading, spacing: 8) {
                    Text("Friend's QR Code")
                        .font(.system(size: 13, weight: .semibold))

                    Text("Paste your friend's Contact QR JSON or import a QR screenshot/PNG:")
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)

                    TextEditor(text: $qrInputText)
                        .font(.system(size: 10, design: .monospaced))
                        .frame(height: 115)
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.35)))

                    HStack(spacing: 8) {
                        Button("Paste") {
                            if let s = NSPasteboard.general.string(forType: .string) {
                                qrInputText = s
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)

                        Button("Import QR Image…") {
                            importQRImage()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)

                        Spacer()

                        Button("Add Friend") {
                            addFriend(from: qrInputText)
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .disabled(qrInputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }

                    if let friend = controller.selectedFriend {
                        HStack(spacing: 6) {
                            Image(systemName: "checkmark.seal.fill")
                                .foregroundColor(.green)
                            VStack(alignment: .leading, spacing: 1) {
                                Text("Matched: \(friend.name)")
                                    .font(.system(size: 12, weight: .semibold))
                                Text("MD5: \(friend.shortMD5)…")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.green.opacity(0.10))
                        .cornerRadius(6)
                    }

                    if !statusBanner.isEmpty {
                        Text(statusBanner)
                            .font(.system(size: 11))
                            .foregroundColor(isError ? .red : .secondary)
                            .lineLimit(2)
                    }
                }
                .frame(maxWidth: .infinity)
            }
        }
        .padding(18)
        .frame(width: 630, height: 375)
    }

    private func saveMyQRPNG() {
        let panel = NSSavePanel()
        panel.title = "Save My shortMSG QR Code"
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "chess_duel_qr.png"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try QRHelper.savePNG(from: controller.myQRJSON, to: url, size: 512)
                statusBanner = "Saved QR PNG to \(url.lastPathComponent)."
                isError = false
            } catch {
                statusBanner = error.localizedDescription
                isError = true
            }
        }
    }

    private func importQRImage() {
        let panel = NSOpenPanel()
        panel.title = "Import Friend's QR Code Image"
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .bmp, .heic]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            if let decoded = QRHelper.decode(url: url) {
                qrInputText = decoded
                addFriend(from: decoded)
            } else {
                statusBanner = "No QR code found in \(url.lastPathComponent)."
                isError = true
            }
        }
    }

    private func addFriend(from text: String) {
        controller.importFriendQRText(text) { result in
            switch result {
            case .success(let friend):
                statusBanner = "Added \(friend.name) (\(friend.shortMD5)). Ready to Host or Join!"
                isError = false
            case .failure(let err):
                statusBanner = err.localizedDescription
                isError = true
            }
        }
    }
}

