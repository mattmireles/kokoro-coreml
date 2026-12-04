import AVFoundation
import Combine

/// An ordered mono PCM queue. Deliver `played` once, after the last sample of a buffer plays.
/// Callbacks from buffers discarded by `stop()` are allowed and are ignored by the player.
@MainActor
public protocol SpeechPlaybackSink: AnyObject {
    func enqueue(_ audio: KokoroAudio, played: @escaping @MainActor @Sendable () -> Void) throws
    func stop()
}

@MainActor
private final class EngineSpeechSink: SpeechPlaybackSink {
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()

    func enqueue(_ audio: KokoroAudio, played: @escaping @MainActor @Sendable () -> Void) throws {
        guard audio.sampleRate == 24_000, !audio.samples.isEmpty else { throw KokoroError.invalidAudioOutput }
        let buffer = try audio.makePCMBuffer()
        if node.engine == nil {
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: buffer.format)
        }
        if !engine.isRunning { try engine.start() }
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { @Sendable _ in
            Task { @MainActor in played() }
        }
        if !node.isPlaying { node.play() }
    }

    func stop() {
        if node.engine != nil { node.stop(); node.reset() }
        engine.stop()
    }
}

/// Streams one producer's text to the speaker, overlapping serial synthesis with playback.
/// Before starting a new producer, cancel its predecessor's delta subscription and call `stop()`.
@MainActor
public final class StreamingSpeechPlayer: ObservableObject {
    public enum State: Sendable, Equatable { case idle, speaking, stopped }
    public typealias Synthesizer = @Sendable (String) async throws -> KokoroAudio

    @Published public private(set) var state: State = .idle
    public private(set) var playbackEpoch: UInt64 = 0
    /// A synthesis or playback failure stops the entire utterance; later segments aren't played out of context.
    public private(set) var lastError: Error?

    private let synthesize: Synthesizer
    private let sink: any SpeechPlaybackSink
    private let warm: @Sendable () async throws -> Void
    private let maxSegmentChars: Int
    private var splitter: SpeechSegmentSplitter
    private var pending: ArraySlice<String> = []
    private var synthesis: Task<Void, Never>?
    private var warming: Task<Void, Error>?
    private var scheduled = 0

    public convenience init(tts: KokoroTTS, voice: KokoroVoiceID = .afHeart,
                            options: KokoroSynthesisOptions = KokoroSynthesisOptions(), maxSegmentChars: Int = 160) {
        self.init(maxSegmentChars: maxSegmentChars,
                  synthesize: { try await tts.synthesize($0, voice: voice, options: options) },
                  prewarm: { try await tts.prewarm(voice: voice, options: options) })
    }

    public init(maxSegmentChars: Int = 160, synthesize: @escaping Synthesizer,
                sink: (any SpeechPlaybackSink)? = nil, prewarm: @escaping @Sendable () async throws -> Void = {}) {
        self.maxSegmentChars = maxSegmentChars
        self.splitter = SpeechSegmentSplitter(maxSegmentChars: maxSegmentChars)
        self.synthesize = synthesize
        self.sink = sink ?? EngineSpeechSink()
        self.warm = prewarm
    }

    /// Warm the synthesizer without scheduling any audio. Concurrent callers share one warmup.
    public func prewarm() async throws {
        if let warming { return try await warming.value }
        let epoch = playbackEpoch
        let task = Task { [warm] in
            try Task.checkCancellation()
            try await warm()
            try Task.checkCancellation()
        }
        warming = task
        defer { if epoch == playbackEpoch { warming = nil } }
        try await task.value
        try Task.checkCancellation()
    }

    public func enqueueDelta(_ delta: String) {
        append(splitter.appendDelta(delta))
    }

    /// Commit the remaining unterminated sentence. Does not interrupt already scheduled sound.
    public func finishStream() {
        append(splitter.finish())
    }

    /// Replace any active stream, including its uncommitted text.
    public func speak(_ text: String) {
        stop()
        enqueueDelta(text)
        finishStream()
    }

    /// Invalidate callbacks *before* stopping the node, which can itself deliver completions.
    public func stop() {
        playbackEpoch += 1
        synthesis?.cancel()
        synthesis = nil
        warming?.cancel()
        warming = nil
        pending = []
        splitter = SpeechSegmentSplitter(maxSegmentChars: maxSegmentChars)
        scheduled = 0
        sink.stop()
        state = .stopped
    }

    private func append(_ segments: [String]) {
        guard !segments.isEmpty else { return }
        lastError = nil
        pending.append(contentsOf: segments)
        state = .speaking
        pump()
    }

    private func pump() {
        // Backpressure: at most the currently playing segment and its successor in PCM memory.
        guard synthesis == nil, scheduled < 2 else { return }
        guard let segment = pending.popFirst() else {
            if scheduled == 0 {
                sink.stop()
                state = .idle
            }
            return
        }
        if pending.isEmpty { pending = [] }
        let epoch = playbackEpoch
        synthesis = Task { [weak self, synthesize] in
            do {
                try Task.checkCancellation()
                let audio = try await synthesize(segment)
                guard let self, playbackEpoch == epoch else { return }
                scheduled += 1
                try sink.enqueue(audio) { [weak self] in
                    guard let self, self.playbackEpoch == epoch else { return }
                    self.scheduled -= 1
                    self.pump()
                }
                synthesis = nil
                pump()
            } catch {
                guard let self, playbackEpoch == epoch else { return }
                lastError = error
                stop()
            }
        }
    }
}
