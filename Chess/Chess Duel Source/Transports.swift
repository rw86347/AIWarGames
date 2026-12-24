import Foundation
import Network

// MARK: - Bonjour Peer-to-Peer Transport (_chessduel._tcp)

struct BonjourPeer: Identifiable, Equatable {
    let id: String
    let name: String
    let endpoint: NWEndpoint

    static func == (lhs: BonjourPeer, rhs: BonjourPeer) -> Bool {
        lhs.id == rhs.id && lhs.name == rhs.name
    }
}

final class BonjourChessTransport {
    static let serviceType = "_chessduel._tcp"

    let localName: String
    private let queue = DispatchQueue(label: "local.chessduel.bonjour")
    private var listener: NWListener?
    private var browser: NWBrowser?
    private var connection: NWConnection?
    private var receiveBuffer = Data()
    private var peersByName: [String: BonjourPeer] = [:]

    var onPeersChanged: (([BonjourPeer]) -> Void)?
    var onConnectionChanged: ((Bool, String) -> Void)?
    var onMessage: ((ChessDuelWire.Message) -> Void)?
    var onProtocolMismatch: ((String, String) -> Void)? // (receivedProto, gameId)

    init(localName: String) {
        self.localName = localName
    }

    func start() {
        queue.async { [weak self] in
            self?.startLocked()
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self else { return }
            self.connection?.cancel()
            self.connection = nil
            self.browser?.cancel()
            self.browser = nil
            self.listener?.cancel()
            self.listener = nil
            self.peersByName.removeAll()
            self.receiveBuffer.removeAll()
            DispatchQueue.main.async {
                self.onPeersChanged?([])
                self.onConnectionChanged?(false, "Stopped")
            }
        }
    }

    private func startLocked() {
        guard listener == nil else { return }

        let tcp = NWProtocolTCP.Options()
        tcp.enableKeepalive = true
        let params = NWParameters(tls: nil, tcp: tcp)
        params.includePeerToPeer = true

        do {
            let l = try NWListener(using: params)
            var txt = NWTXTRecord()
            txt["proto"] = ChessDuelWire.protocolVersion
            l.service = NWListener.Service(name: localName, type: Self.serviceType, txtRecord: txt)
            l.stateUpdateHandler = { [weak self] state in
                guard let self else { return }
                if case .failed(let err) = state {
                    DispatchQueue.main.async {
                        self.onConnectionChanged?(false, "Listener failed: \(err.localizedDescription)")
                    }
                }
            }
            l.newConnectionHandler = { [weak self] conn in
                self?.attachConnectionLocked(conn, peerLabel: "Incoming peer")
            }
            l.start(queue: queue)
            self.listener = l
        } catch {
            DispatchQueue.main.async { [weak self] in
                self?.onConnectionChanged?(false, "Bonjour error: \(error.localizedDescription)")
            }
        }

        let browseParams = NWParameters()
        browseParams.includePeerToPeer = true
        let b = NWBrowser(for: .bonjour(type: Self.serviceType, domain: nil), using: browseParams)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self else { return }
            var next: [String: BonjourPeer] = [:]
            for r in results {
                if case let .service(name, _, _, _) = r.endpoint {
                    if name == self.localName { continue }
                    next[name] = BonjourPeer(id: name, name: name, endpoint: r.endpoint)
                }
            }
            self.peersByName = next
            let sorted = next.values.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
            DispatchQueue.main.async {
                self.onPeersChanged?(sorted)
            }
        }
        b.start(queue: queue)
        self.browser = b
    }

    func connect(to peer: BonjourPeer, onReady: (() -> Void)? = nil) {
        queue.async { [weak self] in
            guard let self else { return }
            let tcp = NWProtocolTCP.Options()
            tcp.enableKeepalive = true
            let params = NWParameters(tls: nil, tcp: tcp)
            params.includePeerToPeer = true
            let conn = NWConnection(to: peer.endpoint, using: params)
            self.attachConnectionLocked(conn, peerLabel: peer.name, onReady: onReady)
        }
    }

    func disconnect() {
        queue.async { [weak self] in
            guard let self else { return }
            self.connection?.cancel()
            self.connection = nil
            self.receiveBuffer.removeAll()
            DispatchQueue.main.async {
                self.onConnectionChanged?(false, "Disconnected")
            }
        }
    }

    private func attachConnectionLocked(_ conn: NWConnection, peerLabel: String, onReady: (() -> Void)? = nil) {
        self.connection?.cancel()
        self.connection = conn
        self.receiveBuffer.removeAll()

        var firedReady = false
        conn.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                DispatchQueue.main.async {
                    self.onConnectionChanged?(true, "Connected to \(peerLabel)")
                    if !firedReady {
                        firedReady = true
                        onReady?()
                    }
                }
                self.receiveLoopLocked(conn)
            case .failed(let err):
                if self.connection === conn {
                    self.connection = nil
                    DispatchQueue.main.async {
                        self.onConnectionChanged?(false, "Connection failed: \(err.localizedDescription)")
                    }
                }
            case .cancelled:
                if self.connection === conn {
                    self.connection = nil
                    DispatchQueue.main.async {
                        self.onConnectionChanged?(false, "Disconnected")
                    }
                }
            default:
                break
            }
        }
        conn.start(queue: queue)
    }

    func send(_ message: ChessDuelWire.Message) {
        guard let json = ChessDuelWire.encode(message) else { return }
        let line = json + "\n"
        guard let data = line.data(using: .utf8) else { return }
        queue.async { [weak self] in
            guard let conn = self?.connection else { return }
            conn.send(content: data, completion: .contentProcessed { _ in })
        }
    }

    private func receiveLoopLocked(_ conn: NWConnection) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let data, !data.isEmpty {
                self.receiveBuffer.append(data)
                while let nl = self.receiveBuffer.firstIndex(of: 0x0A) {
                    let lineData = self.receiveBuffer.subdata(in: self.receiveBuffer.startIndex..<nl)
                    self.receiveBuffer.removeSubrange(self.receiveBuffer.startIndex...nl)
                    if let text = String(data: lineData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
                       !text.isEmpty {
                        switch ChessDuelWire.decodeDetailed(text) {
                        case .ok(let msg):
                            DispatchQueue.main.async {
                                self.onMessage?(msg)
                            }
                        case .protocolMismatch(let receivedProto, let gameId):
                            let errText = "Protocol mismatch: peer uses \(receivedProto) — both sides must upgrade to \(ChessDuelWire.protocolVersion)"
                            let errMsg = ChessDuelWire.Message.protoError(
                                gameId: gameId,
                                expectedProto: ChessDuelWire.protocolVersion,
                                receivedProto: receivedProto,
                                errorMsg: errText
                            )
                            if let json = ChessDuelWire.encode(errMsg),
                               let outData = (json + "\n").data(using: .utf8) {
                                conn.send(content: outData, completion: .contentProcessed { _ in })
                            }
                            DispatchQueue.main.async {
                                self.onProtocolMismatch?(receivedProto, gameId)
                            }
                        case .invalid:
                            break
                        }
                    }
                }
            }
            if isComplete || error != nil {
                if self.connection === conn {
                    self.connection = nil
                    DispatchQueue.main.async {
                        self.onConnectionChanged?(false, "Peer disconnected")
                    }
                }
                return
            }
            self.receiveLoopLocked(conn)
        }
    }
}

// MARK: - shortMSG Encrypted Internet Transport (Unmodified C shortMessage library)

struct ShortMsgContact: Identifiable, Equatable {
    var id: String { md5 }
    let md5: String
    let name: String
    var shortMD5: String { String(md5.prefix(10)) }
}

final class ShortMsgChessTransport {
    private let queue = DispatchQueue(label: "local.chessduel.shortmsg")
    private var client = ShortMsgClient()
    private var isOpen = false
    private var isPolling = false
    private var pollGeneration: UInt64 = 0

    var onMessage: ((String, String, ChessDuelWire.Message) -> Void)? // (senderMD5, senderName, msg)
    var onError: ((String) -> Void)?
    var onProtocolMismatch: ((String, String, String, String) -> Void)? // (senderMD5, senderName, receivedProto, gameId)

    deinit {
        close()
    }

    static var defaultIdentityDirectory: String {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("ChessDuel/identity", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.path
    }

    func open(
        relayURL: String,
        displayName: String,
        identityDir: String = ShortMsgChessTransport.defaultIdentityDirectory,
        completion: @escaping (Result<(md5: String, name: String, qrJSON: String, contacts: [ShortMsgContact]), Error>) -> Void
    ) {
        queue.async { [weak self] in
            guard let self else { return }
            self.stopPollingLocked()
            if self.isOpen {
                shortmsg_close(&self.client)
                self.isOpen = false
            }

            try? FileManager.default.createDirectory(atPath: identityDir, withIntermediateDirectories: true)

            var rc: Int32 = -1
            var created: Int32 = 0
            relayURL.withCString { cRelay in
                identityDir.withCString { cDir in
                    displayName.withCString { cName in
                        var cfg = ShortMsgConfig(
                            relay_url: cRelay,
                            identity_dir: cDir,
                            display_name: cName,
                            poll_wait_sec: 0.5
                        )
                        rc = shortmsg_open(&self.client, &cfg, &created)
                    }
                }
            }

            guard rc == SM_OK else {
                let errStr = shortmsg_last_error(&self.client).map { String(cString: $0) } ?? "Failed to open shortMSG identity"
                DispatchQueue.main.async {
                    completion(.failure(NSError(domain: "ShortMsg", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: errStr])))
                }
                return
            }

            self.isOpen = true
            let md5 = shortmsg_md5(&self.client).map { String(cString: $0) } ?? ""
            let name = shortmsg_name(&self.client).map { String(cString: $0) } ?? displayName

            var qrPtr: UnsafeMutablePointer<CChar>?
            var qrJSON = ""
            if shortmsg_export_qr(&self.client, &qrPtr) == SM_OK, let p = qrPtr {
                qrJSON = String(cString: p)
                sm_string_free(p)
            }

            let contacts = self.listContactsLocked()
            DispatchQueue.main.async {
                completion(.success((md5: md5, name: name, qrJSON: qrJSON, contacts: contacts)))
            }
        }
    }

    func close() {
        queue.async { [weak self] in
            guard let self else { return }
            self.stopPollingLocked()
            if self.isOpen {
                shortmsg_close(&self.client)
                self.isOpen = false
            }
        }
    }

    func addContactQR(_ qrJSON: String, completion: @escaping (Result<(contact: ShortMsgContact, all: [ShortMsgContact]), Error>) -> Void) {
        queue.async { [weak self] in
            guard let self else { return }
            guard self.isOpen else {
                DispatchQueue.main.async {
                    completion(.failure(NSError(domain: "ShortMsg", code: -1, userInfo: [NSLocalizedDescriptionKey: "shortMSG not initialized"])))
                }
                return
            }
            var md5Buf = [CChar](repeating: 0, count: 33)
            let rc = qrJSON.withCString { shortmsg_add_contact_qr(&self.client, $0, &md5Buf) }
            guard rc == SM_OK else {
                let errStr = shortmsg_last_error(&self.client).map { String(cString: $0) } ?? "Invalid Contact QR JSON"
                DispatchQueue.main.async {
                    completion(.failure(NSError(domain: "ShortMsg", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: errStr])))
                }
                return
            }
            let md5 = String(cString: md5Buf)
            let all = self.listContactsLocked()
            let parsedName = QRHelper.parseContactQR(qrJSON)?.name
                ?? all.first(where: { $0.md5 == md5 })?.name
                ?? "Friend"
            let contact = ShortMsgContact(md5: md5, name: parsedName)
            DispatchQueue.main.async {
                completion(.success((contact: contact, all: all)))
            }
        }
    }

    func send(_ message: ChessDuelWire.Message, toMD5: String, completion: ((Error?) -> Void)? = nil) {
        guard let json = ChessDuelWire.encode(message) else {
            DispatchQueue.main.async {
                completion?(NSError(domain: "ShortMsg", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to encode protocol frame"]))
            }
            return
        }
        queue.async { [weak self] in
            guard let self else { return }
            guard self.isOpen else {
                DispatchQueue.main.async {
                    completion?(NSError(domain: "ShortMsg", code: -1, userInfo: [NSLocalizedDescriptionKey: "shortMSG not initialized"]))
                }
                return
            }
            let rc = toMD5.withCString { cTo in
                json.withCString { cText in
                    shortmsg_send(&self.client, cTo, cText)
                }
            }
            if rc != SM_OK {
                let errStr = shortmsg_last_error(&self.client).map { String(cString: $0) } ?? "Send failed"
                DispatchQueue.main.async {
                    let err = NSError(domain: "ShortMsg", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: errStr])
                    self.onError?(errStr)
                    completion?(err)
                }
            } else {
                DispatchQueue.main.async {
                    completion?(nil)
                }
            }
        }
    }

    func startPolling(waitSec: Double = 0.5) {
        queue.async { [weak self] in
            guard let self, self.isOpen else { return }
            if self.isPolling { return }
            self.isPolling = true
            self.pollGeneration &+= 1
            let gen = self.pollGeneration
            self.schedulePollLocked(gen: gen, waitSec: waitSec)
        }
    }

    func stopPolling() {
        queue.async { [weak self] in
            self?.stopPollingLocked()
        }
    }

    private func stopPollingLocked() {
        isPolling = false
        pollGeneration &+= 1
    }

    private func schedulePollLocked(gen: UInt64, waitSec: Double) {
        guard isOpen, isPolling, gen == pollGeneration else { return }

        var msgs: UnsafeMutablePointer<sm_message>?
        var count: Int = 0
        let rc = shortmsg_poll(&client, waitSec, &msgs, &count)
        if rc == SM_OK, let list = msgs, count > 0 {
            for i in 0..<count {
                let m = list[i]
                let sender = m.sender.map { String(cString: $0) } ?? ""
                let senderName = m.sender_name.map { String(cString: $0) } ?? "Opponent"
                let text = m.text.map { String(cString: $0) } ?? ""
                if !text.isEmpty {
                    switch ChessDuelWire.decodeDetailed(text) {
                    case .ok(let decoded):
                        DispatchQueue.main.async { [weak self] in
                            self?.onMessage?(sender, senderName, decoded)
                        }
                    case .protocolMismatch(let receivedProto, let gameId):
                        let errText = "Protocol mismatch: peer uses \(receivedProto) — both sides must upgrade to \(ChessDuelWire.protocolVersion)"
                        let errMsg = ChessDuelWire.Message.protoError(
                            gameId: gameId,
                            expectedProto: ChessDuelWire.protocolVersion,
                            receivedProto: receivedProto,
                            errorMsg: errText
                        )
                        if let json = ChessDuelWire.encode(errMsg), !sender.isEmpty {
                            sender.withCString { cTo in
                                json.withCString { cText in
                                    _ = shortmsg_send(&self.client, cTo, cText)
                                }
                            }
                        }
                        DispatchQueue.main.async { [weak self] in
                            self?.onProtocolMismatch?(sender, senderName, receivedProto, gameId)
                        }
                    case .invalid:
                        break
                    }
                }
            }
            sm_messages_free(list, count)
        } else if rc != SM_OK {
            let errStr = shortmsg_last_error(&client).map { String(cString: $0) } ?? "Relay poll error"
            DispatchQueue.main.async { [weak self] in
                self?.onError?(errStr)
            }
            queue.asyncAfter(deadline: .now() + 1.0) { [weak self] in
                self?.schedulePollLocked(gen: gen, waitSec: waitSec)
            }
            return
        }

        queue.asyncAfter(deadline: .now() + 0.05) { [weak self] in
            self?.schedulePollLocked(gen: gen, waitSec: waitSec)
        }
    }

    private func listContactsLocked() -> [ShortMsgContact] {
        var buf = [CDContactInfo](repeating: CDContactInfo(), count: 64)
        let n = cd_shortmsg_list_contacts(&client, &buf, 64)
        var out: [ShortMsgContact] = []
        for i in 0..<Int(n) {
            let md5 = withUnsafeBytes(of: buf[i].md5) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
            let name = withUnsafeBytes(of: buf[i].name) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
            if !md5.isEmpty {
                out.append(ShortMsgContact(md5: md5, name: name.isEmpty ? "Friend" : name))
            }
        }
        return out
    }
}

