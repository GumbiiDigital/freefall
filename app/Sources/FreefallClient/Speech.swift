import AVFoundation
import Foundation

/// Spoken replies: every `say` line is spoken as it arrives.
///
/// The default engine is the on-device voice (AVSpeechSynthesizer): no key,
/// no network. The optional cloud voice uses the OpenAI key the app already
/// keeps for the brain, streams PCM and starts playing on the first chunk.
/// It is off by default and falls back to the on-device voice without a key.
/// `stop()` silences either engine at once (talk shortcut, Esc).
public protocol SpeechEngine: AnyObject {
    var name: String { get }
    /// Queue one line; lines play in order.
    func speak(_ text: String)
    /// Stop now and drop everything queued.
    func stop()
}

/// What the user picked in Settings > Voice.
public struct SpeechSettings: Equatable, Sendable {
    public enum Engine: String, CaseIterable, Sendable {
        case kokoro  // local neural Kokoro-82M, default
        case system  // macOS AVSpeechSynthesizer fallback
        case openai  // legacy cloud option (unused in local-first mode)
    }

    public var enabled = true
    public var engine: Engine = .system
    /// On-device: an AVSpeechSynthesisVoice identifier or Kokoro voice id.
    public var voice: String?
    /// 0...1, 0.5 is normal speed.
    public var rate: Double = 0.5

    public init(enabled: Bool = true, engine: Engine = .system, voice: String? = nil, rate: Double = 0.5) {
        self.enabled = enabled
        self.engine = engine
        self.voice = voice
        self.rate = rate
    }

    public static let cloudVoices = ["alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]
    public static let kokoroVoices: [(id: String, name: String)] = [
        ("af_heart", "Heart (US Female)"),
        ("af_bella", "Bella (US Female)"),
        ("af_nova", "Nova (US Female)"),
        ("af_sky", "Sky (US Female)"),
        ("am_adam", "Adam (US Male)"),
        ("am_michael", "Michael (US Male)"),
        ("bf_emma", "Emma (UK Female)"),
        ("bm_george", "George (UK Male)"),
    ]
}

public enum Speech {
    /// Local Kokoro-82M HTTP endpoint hosted by the Freefall brain (`port + 7`).
    public static let localKokoroEndpoint = URL(string: "http://127.0.0.1:8772/v1/audio/speech")!

    /// Derive the local Kokoro HTTP endpoint from a loopback `brainURL` (`port + 7`),
    /// falling back to `localKokoroEndpoint` when `brainURL` is nil, non-loopback,
    /// out of range, or would collide with reserved port `8790`.
    public static func kokoroEndpoint(for brainURL: String? = nil) -> URL {
        guard let raw = brainURL?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty,
              let components = URLComponents(string: raw),
              let host = components.host?.lowercased(),
              host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]",
              let port = components.port,
              (1...65_528).contains(port)
        else {
            return localKokoroEndpoint
        }
        let ttsPort = port + 7
        guard ttsPort != 8790, let url = URL(string: "http://127.0.0.1:\(ttsPort)/v1/audio/speech") else {
            return localKokoroEndpoint
        }
        return url
    }

    /// The engine for these settings, or nil when voice is off.
    public static func make(_ s: SpeechSettings, openAIKey: () -> String?, brainURL: String? = nil) -> SpeechEngine? {
        guard s.enabled else { return nil }
        let local = SystemSpeech(voice: s.engine == .system ? s.voice : nil, rate: s.rate)
        if s.engine == .kokoro {
            let valid = Set(SpeechSettings.kokoroVoices.map(\.id))
            let voice = s.voice.flatMap { valid.contains($0) ? $0 : nil } ?? "af_heart"
            return OpenAISpeech(key: "", voice: voice, rate: s.rate, endpoint: kokoroEndpoint(for: brainURL),
                                model: "kokoro-82m", name: "kokoro", fallback: local)
        }
        if s.engine == .openai, let key = openAIKey()?.trimmingCharacters(in: .whitespacesAndNewlines), !key.isEmpty {
            let voice = s.voice.flatMap { SpeechSettings.cloudVoices.contains($0) ? $0 : nil } ?? "alloy"
            return OpenAISpeech(key: key, voice: voice, rate: s.rate, fallback: local)
        }
        return local
    }
}

// MARK: - On-device

public final class SystemSpeech: SpeechEngine {
    public let name = "system"
    let synth = AVSpeechSynthesizer()
    let voice: AVSpeechSynthesisVoice?
    let rate: Float

    public init(voice: String? = nil, rate: Double = 0.5) {
        self.voice = voice.flatMap { AVSpeechSynthesisVoice(identifier: $0) }
        // AVSpeechUtterance's own scale: 0...1, default 0.5.
        let lo = Double(AVSpeechUtteranceMinimumSpeechRate), hi = Double(AVSpeechUtteranceMaximumSpeechRate)
        self.rate = Float(lo + (hi - lo) * min(1, max(0, rate)))
    }

    public func speak(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        let u = AVSpeechUtterance(string: t)
        u.voice = voice
        u.rate = rate
        synth.speak(u)  // queued after anything still speaking
    }

    public func stop() { synth.stopSpeaking(at: .immediate) }

    /// Installed voices for the Settings picker: (identifier, "Name (language)").
    public static var voices: [(id: String, name: String)] {
        AVSpeechSynthesisVoice.speechVoices()
            .sorted { ($0.language, $0.name) < ($1.language, $1.name) }
            .map { ($0.identifier, "\($0.name) (\($0.language))") }
    }
}

// MARK: - Cloud (OpenAI), streamed

/// Where streamed PCM16 24 kHz mono audio goes. `VoicePlayer` plays it.
public protocol PCMSink: AnyObject {
    func play(_ pcm: Data)
    func flush()
}

extension VoicePlayer: PCMSink {}

public final class OpenAISpeech: SpeechEngine {
    public let name: String
    public static let endpoint = URL(string: "https://api.openai.com/v1/audio/speech")!
    public static let model = "gpt-4o-mini-tts"
    /// 100 ms of PCM16 at 24 kHz: the first chunk played, and each after it.
    static let chunkBytes = 4_800

    /// Bytes of the response body as they arrive; throws on a non-2xx status.
    public typealias Fetch = (URLRequest) -> AsyncThrowingStream<Data, Error>

    let key: String
    let voice: String
    let speed: Double
    let endpoint: URL
    let modelName: String
    let sink: PCMSink
    let fetch: Fetch
    let fallback: SpeechEngine?
    /// Plain-words errors (never the key), for the client log.
    public var onError: ((String) -> Void)?

    private let lock = NSLock()
    private var queue: [String] = []
    private var worker: Task<Void, Never>?
    private var generation = 0

    public init(key: String, voice: String = "alloy", rate: Double = 0.5,
                endpoint: URL = OpenAISpeech.endpoint, model: String = OpenAISpeech.model,
                name: String = "openai",
                sink: PCMSink = VoicePlayer(), fallback: SpeechEngine? = nil,
                fetch: @escaping Fetch = OpenAISpeech.urlSessionFetch) {
        self.key = key
        self.voice = voice
        // 0.5 -> 1x; 0 -> 0.5x; 1 -> 2x (the API takes 0.25...4).
        self.speed = pow(2, (min(1, max(0, rate)) - 0.5) * 2)
        self.endpoint = endpoint
        self.modelName = model
        self.name = name
        self.sink = sink
        self.fallback = fallback
        self.fetch = fetch
    }

    public func request(for text: String) -> URLRequest {
        var r = URLRequest(url: endpoint)
        r.httpMethod = "POST"
        r.timeoutInterval = 30
        if !key.isEmpty { r.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = ["model": modelName, "input": text, "voice": voice, "response_format": "pcm",
                                   "speed": (speed * 100).rounded() / 100]
        r.httpBody = try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
        return r
    }

    public func speak(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        lock.lock()
        queue.append(String(t.prefix(4_000)))
        let start = worker == nil
        let gen = generation
        if start { worker = Task { [weak self] in await self?.drain(gen) } }
        lock.unlock()
    }

    public func stop() {
        lock.lock()
        generation += 1
        queue.removeAll()
        worker?.cancel()
        worker = nil
        sink.flush()
        fallback?.stop()
        lock.unlock()
    }

    private func playIfCurrent(_ gen: Int, _ pcm: Data) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard gen == generation && !Task.isCancelled else { return false }
        sink.play(pcm)
        return true
    }

    private func fallbackIfCurrent(_ gen: Int, _ text: String) {
        lock.lock()
        defer { lock.unlock() }
        guard gen == generation && !Task.isCancelled else { return }
        sink.flush()
        fallback?.speak(text)
    }

    func next(_ gen: Int) -> String? {
        lock.lock()
        defer { lock.unlock() }
        guard gen == generation, !queue.isEmpty else {
            if gen == generation { worker = nil }
            return nil
        }
        return queue.removeFirst()
    }

    func current(_ gen: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return gen == generation && !Task.isCancelled
    }

    /// One line at a time; each line's audio is scheduled while it streams,
    /// so the player starts on the first chunk and lines stay in order.
    func drain(_ gen: Int) async {
        while let text = next(gen) {
            var pending = Data()
            var played = false
            do {
                for try await bytes in fetch(request(for: text)) {
                    guard current(gen) else { return }
                    pending.append(bytes)
                    while pending.count >= Self.chunkBytes {
                        guard playIfCurrent(gen, pending.prefix(Self.chunkBytes)) else { return }
                        pending.removeFirst(Self.chunkBytes)
                        played = true
                    }
                }
                let even = pending.count - pending.count % 2
                if even > 0 {
                    guard playIfCurrent(gen, pending.prefix(even)) else { return }
                    played = true
                }
            } catch {
                guard current(gen) else { return }
                let label = name == "kokoro" ? "Kokoro voice" : "cloud voice"
                onError?("\(label) failed: \(Self.describe(error)); using the on-device voice")
                if !played { fallbackIfCurrent(gen, text) }
            }
        }
    }

    public enum FetchError: Error, Equatable { case status(Int) }

    static func describe(_ error: Error) -> String {
        if case FetchError.status(let code) = error { return "HTTP \(code)" }
        return (error as? URLError).map { "network error \($0.code.rawValue)" } ?? "error"
    }

    /// URLSession streaming: yields the body in pieces as they arrive.
    public static func urlSessionFetch(_ request: URLRequest) -> AsyncThrowingStream<Data, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await URLSession.shared.bytes(for: request)
                    if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                        throw FetchError.status(http.statusCode)
                    }
                    var buf = Data()
                    buf.reserveCapacity(chunkBytes)
                    for try await b in bytes {
                        buf.append(b)
                        if buf.count >= chunkBytes {
                            continuation.yield(buf)
                            buf = Data()
                            buf.reserveCapacity(chunkBytes)
                        }
                    }
                    if !buf.isEmpty { continuation.yield(buf) }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
