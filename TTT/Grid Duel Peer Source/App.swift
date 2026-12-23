import SwiftUI
import AppKit
import UniformTypeIdentifiers

let ink = Color(red:0.09,green:0.15,blue:0.23)
let paper = Color(red:0.975,green:0.962,blue:0.926)
let red = Color(red:0.91,green:0.31,blue:0.21)
let teal = Color(red:0.02,green:0.53,blue:0.49)

struct Mark: View {
    let symbol: String
    var body: some View {
        GeometryReader { g in
            let s = g.size.width
            if symbol == "X" {
                ForEach([-45,45], id: \.self) { angle in
                    Capsule().fill(red).frame(width:s*1.18,height:s*0.19)
                        .position(x:s/2,y:s/2).rotationEffect(.degrees(Double(angle)))
                }
            } else if symbol == "O" {
                Circle().strokeBorder(teal,lineWidth:s*0.18)
            }
        }.aspectRatio(1,contentMode:.fit)
    }
}
struct Action: View {
    let text: String
    let icon: String
    var primary = false
    let run: () -> Void
    @State private var hover = false
    var body: some View {
        Button(action:run) {
            HStack(spacing:12) {
                Image(systemName:icon).frame(width:22)
                Text(text).lineLimit(1)
                Spacer()
                Image(systemName:"arrow.right").font(.system(size:14,weight:.bold))
            }.padding(.horizontal,20).frame(height:52)
                .foregroundStyle(primary ? Color.white : ink)
                .background(primary ? ink : Color.white, in:RoundedRectangle(cornerRadius:15))
                .opacity(hover ? 0.8 : 1)
        }.buttonStyle(.plain).onHover { hover = $0 }
    }
}
struct GameView: View {
    @StateObject var game = Match()
    @State var hovered: Int?
    @State var confirm = false
    let sample = ["X","","O","O","X","","","O","X"]
    func grid(_ demo: Bool) -> some View {
        let s: CGFloat = demo ? 64 : 96
        return VStack(spacing:8) {
            ForEach(0..<3) { row in
                HStack(spacing:8) {
                    ForEach(0..<3) { col in
                        let i = row*3+col
                        let mark = demo ? sample[i] : game.board.cells[i]
                        let ghost = !demo && mark.isEmpty && hovered == i && game.humanCanPlay
                        let won = !demo && game.board.line.contains(i)
                        Button { game.move(i) } label: {
                            ZStack {
                                RoundedRectangle(cornerRadius:s*0.2).fill(Color.white)
                                if won {
                                    RoundedRectangle(cornerRadius:s*0.2).fill((mark == "X" ? red : teal).opacity(0.18))
                                }
                                Mark(symbol:ghost ? game.board.next : mark)
                                    .frame(width:s*0.57,height:s*0.57).opacity(ghost ? 0.3 : 1)
                            }.frame(width:s,height:s)
                        }.buttonStyle(.plain).disabled(demo || !game.humanCanPlay || !mark.isEmpty)
                        .onHover { inside in if inside { hovered = i } else if hovered == i { hovered = nil } }
                        .accessibilityLabel("Row \(row+1), column \(col+1), \(mark.isEmpty ? "empty" : mark)")
                    }
                }
            }
        }.shadow(color:ink.opacity(0.055),radius:5,y:3).accessibilityHidden(demo)
    }
    func player(_ index:Int) -> some View {
        let first = index == 0
        let x = game.mode == .local ? first : (game.myMark == "X") == first
        let label = (game.mode == .local ? (x ? "Crosses" : "Noughts") : (first ? "You" : "Opponent")) + (game.isAI(x ? "X" : "O") ? " · AI" : "")
        return HStack {
            Mark(symbol:x ? "X" : "O").frame(width:20,height:20)
            Text(label).font(.system(size:15,weight:.semibold,design:.rounded))
            Spacer()
            Text("\(game.scores[index])").monospacedDigit()
        }.padding(14).background(ink.opacity(0.055),in:RoundedRectangle(cornerRadius:14))
    }
    @ViewBuilder var menu: some View {
        switch game.mode {
        case .lobby:
            grid(true).rotationEffect(.degrees(-6)).padding(.vertical,24)
            Text(game.note.isEmpty ? "Peer-to-peer Wi-Fi and local network" : game.note)
                .font(.callout).foregroundStyle(ink.opacity(0.75)).frame(height:36)
            Action(text:"Host a game",icon:"plus.circle",primary:true,run:game.openTable)
            Action(text:"Join a game",icon:"bonjour",run:game.browse)
            Button("Play on this Mac",action:game.local).buttonStyle(.plain).font(.callout.bold()).padding(.top,8)
        case .hosting, .connecting, .browsing:
            Image(systemName:"bonjour").font(.system(size:56)).foregroundStyle(teal).padding(.top,36)
            Text(game.mode == .hosting ? game.room : game.mode == .connecting ? "Connecting…" : "Nearby games").font(.title.bold())
            if game.mode == .browsing && !game.tables.isEmpty {
                ScrollView {
                    ForEach(game.tables,id:\.self) { endpoint in
                        Action(text:endpoint.tableName,icon:"desktopcomputer") { game.join(endpoint) }
                    }
                }.frame(height:200)
            } else {
                ProgressView().controlSize(.small).padding()
                Text(!game.note.isEmpty ? game.note : game.mode == .hosting ? (game.hostingReady ? "On the other Mac, choose Join a game and select this table." : "Opening table…") : game.mode == .browsing ? "Looking for a nearby Mac…\nKeep Wi-Fi on and allow Local Network access on both Macs." : "Waiting for the other Mac…")
                    .font(.body).frame(height:76)
            }
            Button("Cancel") { game.leave() }.buttonStyle(.plain).padding()
        default: EmptyView()
        }
    }
    var aiPanel: some View {
        VStack(alignment:.leading,spacing:10) {
            HStack(spacing:8) {
                Image(systemName:"cpu").foregroundStyle(teal)
                Text("AI weights").font(.system(size:15,weight:.heavy,design:.rounded))
                Spacer()
            }
            HStack(spacing:8) {
                Button("Load Weights (.json)") { loadWeightsPanel() }.controlSize(.small)
                Button("Reload") { game.reloadWeights() }.controlSize(.small).disabled(game.weightsURL == nil && game.weights == nil)
                Spacer()
            }
            Text(game.weightsStatus).font(.system(size:12,weight:.semibold,design:.rounded)).foregroundStyle(ink.opacity(0.75))
                .lineLimit(2).truncationMode(.middle).multilineTextAlignment(.leading)
                .help(game.weightsURL?.path ?? "")
            if !game.weightsError.isEmpty {
                Text(game.weightsError).font(.system(size:12,weight:.semibold,design:.rounded)).foregroundStyle(red)
                    .lineLimit(4).multilineTextAlignment(.leading)
            }
            Divider()
            if game.mode == .local {
                Text("Players").font(.system(size:13,weight:.bold,design:.rounded))
                HStack(spacing:16) {
                    Toggle("X is AI", isOn:$game.aiX)
                    Toggle("O is AI", isOn:$game.aiO)
                    Spacer()
                }.toggleStyle(.checkbox).font(.system(size:13,design:.rounded)).disabled(game.weights == nil)
            } else {
                Text("My Player").font(.system(size:13,weight:.bold,design:.rounded))
                Picker("", selection:$game.aiMe) {
                    Text("Human").tag(false)
                    Text("AI").tag(true)
                }.pickerStyle(.segmented).labelsHidden().disabled(game.weights == nil)
            }
            Divider()
            Toggle("Auto-rematch when the AI is playing", isOn:$game.autoRematch)
                .toggleStyle(.checkbox).font(.system(size:13,design:.rounded))
            Spacer(minLength:0)
            Text("Weights load automatically from ttt_weights.json next to the app. Use Reload after the trainer saves new weights.")
                .font(.system(size:11,weight:.medium,design:.rounded)).foregroundStyle(ink.opacity(0.55)).multilineTextAlignment(.leading)
        }.padding(14)
        .frame(width:280, alignment:.topLeading)
        .frame(maxHeight:.infinity, alignment:.top)
        .background(Color.white.opacity(0.7),in:RoundedRectangle(cornerRadius:16))
    }
    func loadWeightsPanel() {
        let panel = NSOpenPanel()
        panel.title = "Load AI weights"
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.directoryURL = game.weightsURL?.deletingLastPathComponent()
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Desktop/TTT/TTT")
        if panel.runModal() == .OK, let url = panel.url { game.loadWeights(url) }
    }

    var mainColumn: some View {
        VStack(spacing:10) {
            Spacer(minLength:0)
            Text(game.active ? "ROUND  \(game.round)" : "GRID DUEL  ·  1.1").font(.system(size:12,weight:.heavy,design:.rounded)).tracking(3).foregroundStyle(teal)
            Text(game.status).font(.system(size:34,weight:.heavy,design:.rounded))
            if game.active {
                HStack { player(0); player(1) }
                grid(false)
                if game.board.over {
                    if game.ready { Text("Waiting for opponent…").frame(height:48) }
                    else { Action(text:game.otherReady ? "Accept rematch" : "Play again",icon:"arrow.clockwise",primary:true,run:game.again) }
                } else {
                    Text(game.mode == .local ? "Two players on this Mac" : "Connected  ·  You’re \(game.myMark)").font(.callout).frame(height:48)
                }
                Button("Leave game") { confirm = true }.buttonStyle(.plain).font(.callout)
            } else { menu }
            Spacer(minLength:0)
        }.frame(width:360)
    }
    var body: some View {
        HStack(alignment:.top, spacing:20) {
            mainColumn
            aiPanel.padding(.vertical,16)
        }.padding(.horizontal,20)
        .frame(width:780,height:590)
        .onAppear { if game.weights == nil { game.autoLoadWeights() } }
        .font(.system(size:17,weight:.bold,design:.rounded)).foregroundStyle(ink)
        .multilineTextAlignment(.center).background(paper.ignoresSafeArea()).preferredColorScheme(.light)
        .alert("Leave this game?",isPresented:$confirm) {
            Button("Stay",role:.cancel) {}
            Button("Leave",role:.destructive) { game.leave() }
        } message: { Text("The score will reset.") }
    }
}
class Delegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication) -> Bool { true }
    func applicationDidFinishLaunching(_ notification:Notification) { NSApp.activate(ignoringOtherApps:true) }
}
@main struct GridDuel: App {
    @NSApplicationDelegateAdaptor(Delegate.self) var delegate
    var body: some Scene {
        Window("Grid Duel",id:"game") { GameView() }
            .windowStyle(.hiddenTitleBar).windowResizability(.contentSize)
    }
}
