import Foundation

/// Buffers microphone PCM chunks while the brain WebSocket is still connecting
/// so the opening words of an utterance are never dropped.
public struct PendingAudioQueue: Sendable {
    public struct Chunk: Equatable, Sendable {
        public let seq: UInt32
        public let pcm: Data
        public init(seq: UInt32, pcm: Data) {
            self.seq = seq
            self.pcm = pcm
        }
    }

    public struct Drained: Equatable, Sendable {
        public let chunks: [Chunk]
        public let ended: Bool
    }

    public let maxBytes: Int
    private var chunks: [Chunk] = []
    private var ended = false
    public private(set) var bufferedBytes = 0

    /// Default cap: ~30 seconds of 24 kHz mono int16 PCM (~1.44 MB).
    public init(maxBytes: Int = 24_000 * 2 * 30) {
        self.maxBytes = maxBytes
    }

    public var isEmpty: Bool { chunks.isEmpty && !ended }

    public mutating func enqueue(seq: UInt32, pcm: Data) {
        guard !pcm.isEmpty, bufferedBytes + pcm.count <= maxBytes else { return }
        chunks.append(Chunk(seq: seq, pcm: pcm))
        bufferedBytes += pcm.count
    }

    public mutating func markEnded() {
        ended = true
    }

    public mutating func clear() {
        chunks.removeAll(keepingCapacity: false)
        bufferedBytes = 0
        ended = false
    }

    public mutating func drain() -> Drained {
        let out = Drained(chunks: chunks, ended: ended)
        clear()
        return out
    }
}

/// Pure state machine for the hybrid Start + Left Alt (Left ⌘ + Left ⌥)
/// modifier-only talk chord.
///
/// - Hold >= `tapThreshold` seconds and release -> push-to-talk (sends on release).
/// - Quick tap < `tapThreshold` seconds -> latches hands-free listening until tapped again.
/// - Any non-modifier key while holding (e.g. ⌘⌥I) or Esc while active -> cancels cleanly.
/// - Control (VoiceInk's ⌃⌥), Shift, or right-side ⌘/⌥ modifiers never trigger it.
public struct TalkChordState: Sendable {
    public enum Phase: Equatable, Sendable {
        case idle
        case holding(startedAt: TimeInterval)
        case latched
        case togglingOff
        case cancelled
    }

    public enum Action: Equatable, Sendable {
        case none
        case start
        case stop
        case cancel
    }

    // Standard macOS NSEvent.ModifierFlags & IOKit NX_DEVICE* bitmasks.
    private static let shiftMask: UInt = 1 << 17
    private static let controlMask: UInt = 1 << 18
    private static let optionMask: UInt = 1 << 19
    private static let commandMask: UInt = 1 << 20
    private static let leftCommandMask: UInt = 0x00000008
    private static let leftOptionMask: UInt = 0x00000020

    public let tapThreshold: TimeInterval
    public private(set) var phase: Phase = .idle

    public init(tapThreshold: TimeInterval = 0.35) {
        self.tapThreshold = tapThreshold
    }

    /// True only when Left Command + Left Option are both held, without Control or Shift.
    public static func isChordDown(rawFlags: UInt) -> Bool {
        let hasCmd = (rawFlags & commandMask) != 0
        let hasOpt = (rawFlags & optionMask) != 0
        let hasCtrl = (rawFlags & controlMask) != 0
        let hasShift = (rawFlags & shiftMask) != 0
        let hasLeftCmd = (rawFlags & leftCommandMask) != 0
        let hasLeftOpt = (rawFlags & leftOptionMask) != 0
        return hasCmd && hasOpt && hasLeftCmd && hasLeftOpt && !hasCtrl && !hasShift
    }

    public mutating func flagsChanged(rawFlags: UInt, now: TimeInterval) -> Action {
        let down = Self.isChordDown(rawFlags: rawFlags)
        switch phase {
        case .idle:
            if down {
                phase = .holding(startedAt: now)
                return .start
            }
            return .none
        case .holding(let startedAt):
            if !down {
                if now - startedAt >= tapThreshold {
                    phase = .idle
                    return .stop
                } else {
                    phase = .latched
                    return .none
                }
            }
            return .none
        case .latched:
            if down {
                phase = .togglingOff
            }
            return .none
        case .togglingOff:
            if !down {
                phase = .idle
                return .stop
            }
            return .none
        case .cancelled:
            if !down {
                phase = .idle
            }
            return .none
        }
    }

    /// Called when any non-modifier key is pressed while the chord might be down
    /// (e.g. ⌘⌥I for DevTools) so app shortcuts never trigger voice input.
    public mutating func nonModifierKeyPressed() -> Action {
        if case .holding = phase {
            phase = .cancelled
            return .cancel
        }
        return .none
    }

    /// Esc cancels an active hold or hands-free latched recording without sending.
    public mutating func escapePressed() -> Action {
        switch phase {
        case .holding:
            phase = .cancelled
            return .cancel
        case .latched, .togglingOff:
            phase = .idle
            return .cancel
        case .idle, .cancelled:
            return .none
        }
    }

    public mutating func reset() {
        phase = .idle
    }
}
