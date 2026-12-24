import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Boot Splash / Match Setup Screen
//
// Chess Duel always opens on this screen. It shows who is playing and how,
// lets the players exchange shortMSG QR codes when a peer mode needs it,
// and enters the board with "Begin Match".

enum SideChoice: String, CaseIterable, Identifiable {
    case coinToss, white, black
    var id: String { rawValue }
    var label: String {
        switch self {
        case .coinToss: return "Coin Toss"
        case .white: return "White"
        case .black: return "Black"
        }
    }
}

struct SetupSplashView: View {
    @ObservedObject var controller: ChessDuelController

    @State private var qrInputText: String = ""
    @State private var qrBanner: String = ""
    @State private var qrError: Bool = false
    @State private var bonjourColorChoice: SideChoice = .coinToss

    var body: some View {
        VStack(spacing: 14) {
            header

            // Custom high-contrast mode switch: the native segmented picker draws
            // unselected labels in black, which is unreadable on the dark brown background.
            ContrastSegmentedControl(
                options: PlayMode.allCases.map { ($0, $0.rawValue) },
                selection: $controller.mode
            )
            .frame(width: 420)

            HStack(alignment: .top, spacing: 14) {
                whoHowCard
                    .frame(width: 320)
                setupCard
                    .frame(maxWidth: .infinity)
            }
            .frame(maxHeight: .infinity)

            footer
        }
        .padding(20)
        .frame(width: 920, height: 600)
        // Splash sits on dark brown: use the dark appearance so native controls
        // (bordered buttons, fields) draw light text instead of black.
        .environment(\.colorScheme, .dark)
        .background(
            LinearGradient(colors: [Color(red: 0.20, green: 0.14, blue: 0.09),
                                    Color(red: 0.36, green: 0.25, blue: 0.15)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
        )
        .onAppear {
            if controller.mode != .local { controller.initShortMsgIfNeeded() }
        }
        .onChange(of: controller.mode) { newMode in
            if newMode != .local { controller.initShortMsgIfNeeded() }
        }
        .onChange(of: controller.networkInMatch) { inMatch in
            // A peer match started (challenge accepted / received): go to the board.
            if inMatch && controller.showSetupScreen {
                controller.beginMatchFromSetup()
            }
        }
    }

    // MARK: Header

    private var header: some View {
        HStack(spacing: 14) {
            if let icon = NSApp.applicationIconImage {
                Image(nsImage: icon)
                    .resizable()
                    .frame(width: 56, height: 56)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text("Chess Duel")
                    .font(.system(size: 30, weight: .bold, design: .serif))
                    .foregroundColor(.white)
                Text("Match Setup - choose who is playing and how · 2.0s turn clock")
                    .font(.system(size: 13))
                    .foregroundColor(.white.opacity(0.8))
            }
            Spacer()
            Text(controller.protocolStatusBadge)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(Capsule().fill(Color.white.opacity(0.18)))
                .foregroundColor(.white)
        }
    }

    // MARK: Who & How summary

    private var whoHowCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("WHO IS PLAYING")
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(.secondary)
            HStack(spacing: 10) {
                playerBadge(side: "White", who: whiteWho)
                Text("vs")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundColor(.secondary)
                playerBadge(side: "Black", who: blackWho)
            }
            Text(matchupTitle)
                .font(.system(size: 18, weight: .semibold))

            Divider()

            Text("HOW")
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(.secondary)
            Label(howTitle, systemImage: howIcon)
                .font(.system(size: 14, weight: .medium))
            Text(howDetail)
                .font(.system(size: 12))
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if controller.mode != .local {
                Divider()
                HStack(spacing: 6) {
                    Circle()
                        .fill(controller.protocolAlertMessage != nil ? Color.red : (peerReady ? Color.green : Color.orange))
                        .frame(width: 8, height: 8)
                    Text(controller.protocolAlertMessage ?? peerStatusLine)
                        .font(.system(size: 11, weight: controller.protocolAlertMessage != nil ? .semibold : .regular))
                        .foregroundColor(controller.protocolAlertMessage != nil ? .red : .secondary)
                        .lineLimit(3)
                }
            }

            Divider()
            VStack(alignment: .leading, spacing: 3) {
                Text("AI WEIGHTS")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(.secondary)
                Text("\(controller.weightsFileName) · \(controller.weightsGamesTrained) games")
                    .font(.system(size: 11, design: .monospaced))
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            Spacer()
        }
        .padding(16)
        .frame(maxHeight: .infinity, alignment: .topLeading)
        .background(RoundedRectangle(cornerRadius: 12).fill(Color(NSColor.windowBackgroundColor)))
    }

    private func playerBadge(side: String, who: String) -> some View {
        VStack(spacing: 4) {
            ZStack {
                Circle()
                    .fill(side == "White" ? Color.white : Color.black)
                    .overlay(Circle().stroke(Color.secondary, lineWidth: 1))
                    .frame(width: 34, height: 34)
                Image(systemName: who.hasPrefix("AI") ? "cpu" : (who.hasPrefix("Opponent") ? "person.2" : "person.fill"))
                    .foregroundColor(side == "White" ? .black : .white)
            }
            Text(side)
                .font(.system(size: 11, weight: .semibold))
            Text(who)
                .font(.system(size: 11))
                .foregroundColor(.secondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity)
    }

    private var meLabel: String { controller.myPlayerIsAI ? "AI (me)" : "Me" }
    private let opponentLabel = "Opponent"

    /// In peer modes the host's chosen color is only a preference until the match starts;
    /// shortMSG shows "me" as White by default.
    private var iAmWhiteInPeerPreview: Bool {
        controller.mode == .shortMsg ? true : bonjourColorChoice != .black
    }

    private var whiteWho: String {
        switch controller.mode {
        case .local: return controller.whiteIsAI ? "AI" : "Human"
        case .bonjour, .shortMsg: return iAmWhiteInPeerPreview ? meLabel : opponentLabel
        }
    }

    private var blackWho: String {
        switch controller.mode {
        case .local: return controller.blackIsAI ? "AI" : "Human"
        case .bonjour, .shortMsg: return iAmWhiteInPeerPreview ? opponentLabel : meLabel
        }
    }

    private var matchupTitle: String {
        switch controller.mode {
        case .local:
            switch (controller.whiteIsAI, controller.blackIsAI) {
            case (false, false): return "Human vs Human"
            case (true, true): return "AI vs AI"
            case (false, true): return "Human (White) vs AI (Black)"
            case (true, false): return "AI (White) vs Human (Black)"
            }
        case .bonjour, .shortMsg:
            return controller.myPlayerIsAI ? "My AI vs Remote Opponent" : "Me (Human) vs Remote Opponent"
        }
    }

    private var howTitle: String {
        switch controller.mode {
        case .local: return "On this Mac (local)"
        case .bonjour: return "Nearby Mac over Bonjour (local network)"
        case .shortMsg: return "Remote peer over shortMSG (Internet)"
        }
    }

    private var howIcon: String {
        switch controller.mode {
        case .local: return "desktopcomputer"
        case .bonjour: return "wifi"
        case .shortMsg: return "qrcode"
        }
    }

    private var howDetail: String {
        switch controller.mode {
        case .local:
            return "Both sides play on this Mac. Choose Human or AI for White and Black."
        case .bonjour:
            return "Find a nearby Mac running Chess Duel. If Bonjour can't connect" +
                (controller.autoFallbackToShortMsg ? ", the match falls back to shortMSG, which uses QR code exchange to pair." : ".")
        case .shortMsg:
            return "Encrypted match over the shortMSG relay. Exchange QR codes to pair with your opponent, then Host or Join."
        }
    }

    private var peerReady: Bool {
        controller.mode == .bonjour
            ? !controller.bonjourPeers.isEmpty || controller.selectedFriend != nil
            : controller.selectedFriend != nil
    }

    private var peerStatusLine: String {
        switch controller.mode {
        case .bonjour:
            var s = controller.bonjourStatus
            if controller.autoFallbackToShortMsg {
                s += controller.selectedFriend.map { " · shortMSG fallback: \($0.name)" } ?? " · shortMSG fallback: no friend paired"
            }
            return s
        case .shortMsg:
            if let f = controller.selectedFriend { return "Paired with \(f.name) (\(f.shortMD5)) · \(controller.shortMsgStatus)" }
            return "No friend paired - exchange QR codes · \(controller.shortMsgStatus)"
        case .local:
            return ""
        }
    }

    // MARK: Setup card (per mode)

    private var setupCard: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                switch controller.mode {
                case .local: localSetup
                case .bonjour: bonjourSetup
                case .shortMsg: shortMsgSetup
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxHeight: .infinity)
        .background(RoundedRectangle(cornerRadius: 12).fill(Color(NSColor.windowBackgroundColor)))
    }

    private var localSetup: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Players on This Mac")
                .font(.system(size: 14, weight: .semibold))
            sideChoice(title: "White", isAI: $controller.whiteIsAI)
            sideChoice(title: "Black", isAI: $controller.blackIsAI)
            Divider()
            Text("When a game ends, a Game Over popup shows the result; OK starts the next game.")
                .font(.system(size: 11))
                .foregroundColor(.secondary)
            Text("Press Begin Match to start. The game waits on this screen until then.")
                .font(.system(size: 11))
                .foregroundColor(.secondary)
        }
    }

    private func sideChoice(title: String, isAI: Binding<Bool>) -> some View {
        HStack(spacing: 10) {
            Text(title)
                .font(.system(size: 13, weight: .medium))
                .frame(width: 50, alignment: .leading)
            Picker("", selection: isAI) {
                Text("Human").tag(false)
                Text("AI").tag(true)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 180)
        }
    }

    private var myPlayerChoice: some View {
        HStack(spacing: 10) {
            Text("My Player:")
                .font(.system(size: 13, weight: .medium))
            Picker("", selection: $controller.myPlayerIsAI) {
                Text("Human").tag(false)
                Text("AI").tag(true)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 180)
        }
    }

    private var bonjourSetup: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Nearby Match (Bonjour)")
                .font(.system(size: 14, weight: .semibold))
            myPlayerChoice

            HStack(spacing: 10) {
                Text("Play as:")
                    .font(.system(size: 13, weight: .medium))
                Picker("", selection: $bonjourColorChoice) {
                    ForEach(SideChoice.allCases) { c in
                        Text(c.label).tag(c)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 220)
                Button("Find Match") { findBonjourMatch() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                Toggle("Fallback to shortMSG", isOn: $controller.autoFallbackToShortMsg)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 11))
            }

            if !controller.coinTossNote.isEmpty {
                Text(controller.coinTossNote)
                    .font(.system(size: 11, weight: .semibold))
            }

            if controller.bonjourPeers.isEmpty {
                Text("Searching for nearby Macs running Chess Duel…")
                    .font(.system(size: 11))
                    .foregroundColor(.secondary)
            } else {
                ForEach(controller.bonjourPeers) { peer in
                    HStack(spacing: 6) {
                        Image(systemName: "desktopcomputer").foregroundColor(.accentColor)
                        Text(peer.name).font(.system(size: 12, weight: .medium)).lineLimit(1)
                        Spacer()
                        Button(bonjourColorChoice == .coinToss ? "Play (Coin Toss)" : "Play \(bonjourColorChoice.label)") {
                            challengeBonjour(peer)
                        }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(Color.secondary.opacity(0.08))
                    .cornerRadius(6)
                }
            }

            if controller.autoFallbackToShortMsg {
                Divider()
                qrExchange(compact: true)
            }
        }
    }

    private var shortMsgSetup: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Remote Match (shortMSG)")
                .font(.system(size: 14, weight: .semibold))

            HStack(spacing: 6) {
                TextField("Relay URL", text: $controller.relayURL)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11, design: .monospaced))
                TextField("Name", text: $controller.displayName)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11))
                    .frame(width: 100)
                Button("Apply") { controller.initShortMsgIfNeeded(forceReopen: true) }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }

            myPlayerChoice
            Divider()
            qrExchange(compact: false)
            Divider()

            HStack(spacing: 8) {
                Button("Host as White") { controller.hostShortMsgMatch(asColor: .white) }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(controller.selectedFriend == nil)
                Button("Host as Black") { controller.hostShortMsgMatch(asColor: .black) }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(controller.selectedFriend == nil)
                Button("Join (Wait for Challenge)") { controller.joinShortMsgMatch() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                Spacer()
            }
            Button {
                controller.hostShortMsgMatchByCoinToss()
            } label: {
                Label("Host (Coin Toss)", systemImage: "circle.lefthalf.filled")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(controller.selectedFriend == nil)
            .help("Randomly pick White or Black, then host")

            if !controller.coinTossNote.isEmpty {
                Text(controller.coinTossNote)
                    .font(.system(size: 11, weight: .semibold))
            }

            Text(controller.shortMsgStatus)
                .font(.system(size: 11))
                .foregroundColor(.secondary)
                .lineLimit(1)
            if let err = controller.shortMsgError {
                Text(err).font(.system(size: 10)).foregroundColor(.red).lineLimit(2)
            }
        }
    }

    // MARK: QR Code Exchange (inline)

    private func qrExchange(compact: Bool) -> some View {
        let side: CGFloat = compact ? 110 : 140
        return VStack(alignment: .leading, spacing: 6) {
            Label(compact ? "QR Code Exchange (for shortMSG fallback)" : "QR Code Exchange", systemImage: "qrcode")
                .font(.system(size: 13, weight: .semibold))

            HStack(alignment: .top, spacing: 14) {
                VStack(spacing: 5) {
                    Text("My QR Code")
                        .font(.system(size: 11, weight: .semibold))
                    if let img = controller.myQRImage {
                        Image(nsImage: img)
                            .interpolation(.none)
                            .resizable()
                            .scaledToFit()
                            .frame(width: side, height: side)
                            .background(Color.white)
                            .cornerRadius(6)
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.3)))
                    } else {
                        RoundedRectangle(cornerRadius: 6)
                            .fill(Color.secondary.opacity(0.1))
                            .frame(width: side, height: side)
                            .overlay(Text("Connecting…").font(.system(size: 11)).foregroundColor(.secondary))
                    }
                    HStack(spacing: 4) {
                        Button("Copy") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(controller.myQRJSON, forType: .string)
                            qrBanner = "Copied my QR text."
                            qrError = false
                        }
                        .disabled(controller.myQRJSON.isEmpty)
                        Button("Save PNG…") { saveMyQRPNG() }
                            .disabled(controller.myQRJSON.isEmpty)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text("Opponent's QR Code")
                        .font(.system(size: 11, weight: .semibold))
                    Text("Paste the opponent's QR text, or import a QR image:")
                        .font(.system(size: 10))
                        .foregroundColor(.secondary)
                    TextEditor(text: $qrInputText)
                        .font(.system(size: 10, design: .monospaced))
                        .frame(height: compact ? 44 : 64)
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.35)))
                    HStack(spacing: 4) {
                        Button("Paste") {
                            if let s = NSPasteboard.general.string(forType: .string) { qrInputText = s }
                        }
                        Button("Import QR Image…") { importQRImage() }
                        Spacer()
                        Button("Add Opponent") { addFriend(from: qrInputText) }
                            .buttonStyle(.borderedProminent)
                            .disabled(qrInputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)

                    if controller.contacts.count > 1 {
                        Picker("Paired:", selection: Binding<String>(
                            get: { controller.selectedFriend?.md5 ?? "" },
                            set: { md5 in controller.selectedFriend = controller.contacts.first(where: { $0.md5 == md5 }) }
                        )) {
                            ForEach(controller.contacts, id: \.md5) { c in
                                Text("\(c.name) (\(c.shortMD5))").tag(c.md5)
                            }
                        }
                        .font(.system(size: 11))
                    }

                    if let f = controller.selectedFriend {
                        Label("Paired with \(f.name)", systemImage: "checkmark.seal.fill")
                            .font(.system(size: 11))
                            .foregroundColor(.green)
                    }
                    if !qrBanner.isEmpty {
                        Text(qrBanner)
                            .font(.system(size: 10))
                            .foregroundColor(qrError ? .red : .secondary)
                            .lineLimit(2)
                    }
                }
            }
        }
    }

    private func saveMyQRPNG() {
        let panel = NSSavePanel()
        panel.title = "Save My shortMSG QR Code"
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "chess_duel_qr.png"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try QRHelper.savePNG(from: controller.myQRJSON, to: url, size: 512)
                qrBanner = "Saved QR PNG to \(url.lastPathComponent)."
                qrError = false
            } catch {
                qrBanner = error.localizedDescription
                qrError = true
            }
        }
    }

    private func importQRImage() {
        let panel = NSOpenPanel()
        panel.title = "Import Opponent's QR Code Image"
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .bmp, .heic]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            if let decoded = QRHelper.decode(url: url) {
                qrInputText = decoded
                addFriend(from: decoded)
            } else {
                qrBanner = "No QR code found in \(url.lastPathComponent)."
                qrError = true
            }
        }
    }

    private func addFriend(from text: String) {
        controller.importFriendQRText(text) { result in
            switch result {
            case .success(let friend):
                qrBanner = "Paired with \(friend.name) (\(friend.shortMD5))."
                qrError = false
            case .failure(let err):
                qrBanner = err.localizedDescription
                qrError = true
            }
        }
    }

    private func findBonjourMatch() {
        switch bonjourColorChoice {
        case .coinToss: controller.findMatchByCoinToss()
        case .white: controller.coinTossNote = ""; controller.findMatch(asColor: .white)
        case .black: controller.coinTossNote = ""; controller.findMatch(asColor: .black)
        }
    }

    private func challengeBonjour(_ peer: BonjourPeer) {
        switch bonjourColorChoice {
        case .coinToss: controller.challengeBonjourPeerByCoinToss(peer)
        case .white: controller.coinTossNote = ""; controller.challengeBonjourPeer(peer, asColor: .white)
        case .black: controller.coinTossNote = ""; controller.challengeBonjourPeer(peer, asColor: .black)
        }
    }

    // MARK: Footer

    private var footer: some View {
        HStack {
            Text(footerHint)
                .font(.system(size: 12))
                .foregroundColor(.white.opacity(0.85))
            Spacer()
            // Peer modes: the board opens automatically when a peer match starts.
            // "Begin Match" only enters the board for This Mac, so it never drops the
            // player onto an idle board where nobody moves.
            Button {
                controller.beginMatchFromSetup()
            } label: {
                Label(beginLabel, systemImage: controller.mode == .local ? "play.fill" : "hourglass")
                    .font(.system(size: 14, weight: .semibold))
                    .padding(.horizontal, 10)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .keyboardShortcut(.defaultAction)
            .disabled(controller.mode != .local)
            .help(controller.mode == .local
                  ? "Start the game on this Mac"
                  : "The board opens automatically when the peer match starts")
        }
    }

    private var beginLabel: String {
        controller.mode == .local ? "Begin Match" : "Waiting for opponent…"
    }

    private var footerHint: String {
        switch controller.mode {
        case .local: return "\(matchupTitle) · on this Mac"
        case .bonjour: return "Use Find Match or Play on a nearby Mac; the board opens automatically when the match starts."
        case .shortMsg: return "Host or Join after pairing; the board opens automatically when the match starts."
        }
    }
}

// MARK: - Game Over Popup

struct GameOverPopup: View {
    @ObservedObject var controller: ChessDuelController

    private var iconName: String {
        switch controller.gameOverHeadline {
        case "Draw": return "equal.circle.fill"
        case "You Lose", "Black Wins": return controller.mode == .local ? "crown.fill" : "xmark.circle.fill"
        default: return "crown.fill"
        }
    }

    var body: some View {
        ZStack {
            Color.black.opacity(0.35)
            VStack(spacing: 12) {
                Image(systemName: iconName)
                    .font(.system(size: 40))
                    .foregroundColor(controller.gameOverHeadline == "Draw" ? .secondary : .orange)
                Text("Game Over")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.secondary)
                Text(controller.gameOverHeadline)
                    .font(.system(size: 26, weight: .bold))
                Text(controller.gameOverDetail)
                    .font(.system(size: 13))
                    .foregroundColor(.secondary)
                Text("Score  W \(controller.whiteWins) · D \(controller.draws) · B \(controller.blackWins)")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundColor(.secondary)
                HStack(spacing: 10) {
                    if controller.canUndo {
                        Button("Undo") { controller.undoMove() }
                            .buttonStyle(.bordered)
                    }
                    Button("OK") { controller.acknowledgeGameOverAndRestart() }
                        .buttonStyle(.borderedProminent)
                        .keyboardShortcut(.defaultAction)
                        .frame(minWidth: 80)
                    Button("Match Setup") { controller.returnToSetup() }
                        .buttonStyle(.bordered)
                }
                .padding(.top, 4)
                Text("OK starts a new game")
                    .font(.system(size: 10))
                    .foregroundColor(.secondary)
            }
            .padding(26)
            .frame(minWidth: 320)
            .background(RoundedRectangle(cornerRadius: 14).fill(Color(NSColor.windowBackgroundColor)))
            .shadow(radius: 20)
        }
    }
}

// MARK: - High-contrast segmented control for dark backgrounds

extension SetupSplashView {
    static let cream = Color(red: 1.0, green: 0.96, blue: 0.86)
}

struct ContrastSegmentedControl<Value: Hashable>: View {
    let options: [(Value, String)]
    @Binding var selection: Value

    private let cream = Color(red: 1.0, green: 0.96, blue: 0.86)

    var body: some View {
        HStack(spacing: 3) {
            ForEach(options.indices, id: \.self) { i in
                let (value, label) = options[i]
                let selected = value == selection
                Button {
                    selection = value
                } label: {
                    Text(label)
                        .font(.system(size: 13, weight: selected ? .bold : .semibold))
                        .foregroundColor(selected ? Color(red: 0.16, green: 0.10, blue: 0.05) : cream)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                        .background(
                            RoundedRectangle(cornerRadius: 7)
                                .fill(selected ? cream : Color.white.opacity(0.10))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 7)
                                .stroke(selected ? Color.white.opacity(0.9) : cream.opacity(0.35), lineWidth: 1)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(label)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
        .padding(3)
        .background(RoundedRectangle(cornerRadius: 9).fill(Color.black.opacity(0.35)))
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(cream.opacity(0.45), lineWidth: 1))
    }
}
