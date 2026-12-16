import Foundation
import Testing
@testable import FreefallCore

@Suite struct TalkInputTests {
    // MARK: - PendingAudioQueue

    @Test func audioQueueBuffersAndFlushesInOrderWithEndMarker() {
        var q = PendingAudioQueue(maxBytes: 1024)
        #expect(q.isEmpty)
        q.enqueue(seq: 1, pcm: Data([1, 2, 3, 4]))
        q.enqueue(seq: 2, pcm: Data([5, 6]))
        q.markEnded()
        #expect(!q.isEmpty)

        let drained = q.drain()
        #expect(drained.chunks.map(\.seq) == [1, 2])
        #expect(drained.chunks.map(\.pcm) == [Data([1, 2, 3, 4]), Data([5, 6])])
        #expect(drained.ended == true)
        #expect(q.isEmpty)
    }

    @Test func audioQueueRespectsCapAndCancelClears() {
        var q = PendingAudioQueue(maxBytes: 6)
        q.enqueue(seq: 1, pcm: Data([1, 2, 3, 4]))
        q.enqueue(seq: 2, pcm: Data([5, 6, 7, 8]))  // would exceed 6 bytes; dropped cleanly
        #expect(q.bufferedBytes == 4)
        q.clear()
        #expect(q.isEmpty && q.bufferedBytes == 0)
    }

    // MARK: - TalkChordState (Start + Left Alt = Left Command + Left Option)

    static let leftCmd: UInt = 0x00000008
    static let rightCmd: UInt = 0x00000010
    static let leftOpt: UInt = 0x00000020
    static let rightOpt: UInt = 0x00000040
    static let cmdFlag: UInt = 1 << 20
    static let optFlag: UInt = 1 << 19
    static let ctrlFlag: UInt = 1 << 18
    static let shiftFlag: UInt = 1 << 17

    static let startPlusLeftAlt = cmdFlag | optFlag | leftCmd | leftOpt
    static let voiceInkCtrlAlt = ctrlFlag | optFlag | leftOpt
    static let rightSideChord = cmdFlag | optFlag | rightCmd | rightOpt

    @Test func pushToTalkHoldStartsAndReleaseSends() {
        var state = TalkChordState(tapThreshold: 0.35)
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt, now: 10.0) == .start)
        // Repeated flagsChanged while still held does nothing.
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt, now: 10.2) == .none)
        // Held >= 0.35s -> releasing stops and sends.
        #expect(state.flagsChanged(rawFlags: 0, now: 10.6) == .stop)
        #expect(state.phase == .idle)
    }

    @Test func quickTapLatchesHandsFreeAndSecondTapStops() {
        var state = TalkChordState(tapThreshold: 0.35)
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt, now: 1.0) == .start)
        // Release after 0.15s (< 0.35s) latches hands-free listening.
        #expect(state.flagsChanged(rawFlags: 0, now: 1.15) == .none)
        #expect(state.phase == .latched)
        // Second tap starts toggling off, release sends.
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt, now: 3.0) == .none)
        #expect(state.flagsChanged(rawFlags: 0, now: 3.1) == .stop)
        #expect(state.phase == .idle)
    }

    @Test func regularKeyWhileHoldingCancelsAppShortcut() {
        var state = TalkChordState(tapThreshold: 0.35)
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt, now: 1.0) == .start)
        // Pressing 'I' (Cmd+Opt+I DevTools) cancels listening instead of sending audio.
        #expect(state.nonModifierKeyPressed() == .cancel)
        #expect(state.flagsChanged(rawFlags: 0, now: 1.2) == .none)
        #expect(state.phase == .idle)
    }

    @Test func ignoresVoiceInkControlChordAndRightModifiers() {
        var state = TalkChordState(tapThreshold: 0.35)
        // VoiceInk Ctrl+Alt must never trigger Freefall.
        #expect(state.flagsChanged(rawFlags: Self.voiceInkCtrlAlt, now: 1.0) == .none)
        // Adding Control to Start+Left Alt must not trigger.
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt | Self.ctrlFlag, now: 1.1) == .none)
        // Adding Shift must not trigger.
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt | Self.shiftFlag, now: 1.2) == .none)
        // Right Command + Right Option must not trigger.
        #expect(state.flagsChanged(rawFlags: Self.rightSideChord, now: 1.3) == .none)
        #expect(state.phase == .idle)
    }

    @Test func escapeCancelsLatchedOrHeldRecording() {
        var state = TalkChordState(tapThreshold: 0.35)
        #expect(state.flagsChanged(rawFlags: Self.startPlusLeftAlt, now: 1.0) == .start)
        #expect(state.flagsChanged(rawFlags: 0, now: 1.1) == .none)
        #expect(state.phase == .latched)
        #expect(state.escapePressed() == .cancel)
        #expect(state.phase == .idle)
    }
}
