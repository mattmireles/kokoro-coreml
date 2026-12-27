import XCTest
@testable import KokoroTTS

@MainActor
private final class RecordingSink: SpeechPlaybackSink {
    var buffers: [Float] = []
    var completions: [@MainActor @Sendable () -> Void] = []
    var stops = 0
    var fail = false

    func enqueue(_ audio: KokoroAudio, played: @escaping @MainActor @Sendable () -> Void) throws {
        if fail { throw KokoroError.invalidAudioOutput }
        buffers.append(contentsOf: audio.samples)
        completions.append(played)
    }

    func stop() { stops += 1 }
}

@MainActor
private final class SynthGate {
    var calls: [String] = []
    var cancelled: [String] = []
    var waiting: [String: CheckedContinuation<Float, Never>] = [:]

    func synthesize(_ text: String) async -> KokoroAudio {
        calls.append(text)
        let sample = await withCheckedContinuation { waiting[text] = $0 }
        if Task.isCancelled { cancelled.append(text) }
        // Deliberately return audio even on cancellation, like a non-interruptible prediction.
        return KokoroAudio(samples: [sample])
    }

    func resume(_ text: String, _ sample: Float) { waiting.removeValue(forKey: text)?.resume(returning: sample) }
}

final class StreamingSpeechPlayerTests: XCTestCase {
    private enum Timeout: Error { case waitingForEvent }

    @MainActor
    private func until(_ condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(3)
        while !condition() {
            guard ContinuousClock.now < deadline else { throw Timeout.waitingForEvent }
            try await Task.sleep(for: .milliseconds(1))
        }
    }

    @MainActor
    func testIncrementalStartsBeforeFinishAndDrainsInOrderWithBoundedLookahead() async throws {
        let gate = SynthGate(), sink = RecordingSink()
        let player = StreamingSpeechPlayer(synthesize: { await gate.synthesize($0) }, sink: sink)
        player.enqueueDelta("First. Sec")
        try await until { gate.calls == ["First."] }
        XCTAssertEqual(player.state, .speaking)
        player.enqueueDelta("ond. Last")
        player.finishStream()
        gate.resume("First.", 1)
        try await until { gate.waiting["Second."] != nil }
        gate.resume("Second.", 2)
        try await until { sink.buffers == [1, 2] }
        XCTAssertEqual(gate.calls, ["First.", "Second."])
        sink.completions[0]()
        try await until { gate.waiting["Last"] != nil }
        gate.resume("Last", 3)
        try await until { sink.buffers == [1, 2, 3] }
        sink.completions[1]()
        XCTAssertEqual(player.state, .speaking)
        sink.completions[2]()
        XCTAssertEqual(player.state, .idle)
    }

    @MainActor
    func testStopDropsStaleSynthesisCompletionsAndUncommittedText() async throws {
        let gate = SynthGate(), sink = RecordingSink()
        let player = StreamingSpeechPlayer(synthesize: { await gate.synthesize($0) }, sink: sink)
        player.enqueueDelta("One. Two. Discard. partial")
        try await until { gate.waiting["One."] != nil }
        gate.resume("One.", 1)
        try await until { gate.waiting["Two."] != nil }
        let epoch = player.playbackEpoch
        player.stop()
        XCTAssertEqual(sink.stops, 1)
        XCTAssertEqual(player.state, .stopped)
        XCTAssertEqual(player.playbackEpoch, epoch + 1)
        player.enqueueDelta("New")
        player.finishStream()
        try await until { gate.waiting["New"] != nil }
        gate.resume("New", 3)
        try await until { sink.buffers == [1, 3] }
        gate.resume("Two.", 2)
        try await until { gate.cancelled == ["Two."] }
        sink.completions[0]() // AVAudioPlayerNode may deliver this even after stop.
        XCTAssertEqual(player.state, .speaking)
        sink.completions[1]()
        XCTAssertEqual(player.state, .idle)
        XCTAssertEqual(gate.calls, ["One.", "Two.", "New"])
        XCTAssertEqual(sink.buffers, [1, 3])
    }

    @MainActor
    func testSpeakReplacesPendingTextAndPlaybackFailureStopsUtterance() async throws {
        let sink = RecordingSink()
        sink.fail = true
        let player = StreamingSpeechPlayer(synthesize: { _ in KokoroAudio(samples: [1]) }, sink: sink)
        player.enqueueDelta("Discard partial")
        player.speak("Replacement. Never scheduled.")
        try await until { player.lastError != nil }
        XCTAssertTrue(sink.buffers.isEmpty)
        XCTAssertEqual(player.state, .stopped)
        sink.fail = false
        player.speak("Retry.")
        try await until { sink.buffers == [1] }
        XCTAssertNil(player.lastError)
        sink.completions[0]()
        XCTAssertEqual(player.state, .idle)
    }

    @MainActor
    func testStopAlsoCancelsPendingWarmup() async throws {
        let gate = SynthGate(), sink = RecordingSink()
        let player = StreamingSpeechPlayer(synthesize: { _ in throw KokoroError.invalidAudioOutput },
                                           sink: sink, prewarm: { _ = await gate.synthesize("warm") })
        let warm = Task { try await player.prewarm() }
        try await until { gate.waiting["warm"] != nil }
        player.stop()
        gate.resume("warm", 0)
        do {
            try await warm.value
            XCTFail("A stopped prewarm should not report success")
        } catch is CancellationError {}
        XCTAssertEqual(gate.cancelled, ["warm"])
        XCTAssertEqual(player.state, .stopped)
        XCTAssertTrue(sink.buffers.isEmpty)
    }

    @MainActor
    func testPrewarmDoesNotSpeakOrChangeEpoch() async throws {
        let done = expectation(description: "warm hook")
        let sink = RecordingSink()
        let player = StreamingSpeechPlayer(synthesize: { _ in throw KokoroError.invalidAudioOutput },
                                           sink: sink, prewarm: { done.fulfill() })
        try await player.prewarm()
        await fulfillment(of: [done], timeout: 1)
        XCTAssertEqual(player.state, .idle)
        XCTAssertEqual(player.playbackEpoch, 0)
        XCTAssertTrue(sink.buffers.isEmpty)
    }
}
