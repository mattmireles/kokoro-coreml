/// Commits complete spoken sentences from append-only text. Within a sentence,
/// prefers clause breaks to whitespace when the synthesis length budget fills.
public struct SpeechSegmentSplitter: Sendable {
    public let maxSegmentChars: Int
    private var pending = ""

    /// The limit counts Swift `Character`s. An indivisible token can exceed it.
    public init(maxSegmentChars: Int = 160) {
        self.maxSegmentChars = max(1, maxSegmentChars)
    }

    public static func split(_ text: String, maxChars: Int = 160) -> [String] {
        var splitter = Self(maxSegmentChars: maxChars)
        return splitter.appendDelta(text) + splitter.finish()
    }

    /// A delta edge alone is not a sentence boundary: `3.` + `14`, `e.` + `g.`,
    /// or trailing quotation marks can arrive separately. Whitespace confirms
    /// a terminal mark immediately; `finish()` confirms end of input.
    public mutating func appendDelta(_ delta: String) -> [String] {
        guard !delta.isEmpty else { return [] }
        pending += delta
        return drain(final: false)
    }

    /// Flushes a final, possibly unpunctuated tail and resets the accumulator.
    public mutating func finish() -> [String] {
        drain(final: true)
    }

    private mutating func drain(final: Bool) -> [String] {
        var rest = pending[...].drop(while: \.isWhitespace)
        var segments: [String] = []
        while !rest.isEmpty, let cut = nextCut(in: rest, final: final) {
            let head = rest[..<cut].dropLast(while: \.isWhitespace)
            if !head.isEmpty { segments.append(String(head)) }
            rest = rest[cut...].drop(while: \.isWhitespace)
        }
        pending = String(rest)
        return segments
    }

    private func nextCut(in text: Substring, final: Bool) -> String.Index? {
        var clause: String.Index?
        var space: String.Index?
        var abbreviationSpace: String.Index?
        var tokenStart = text.startIndex
        var length = 0
        for i in text.indices {
            let c = text[i]
            let after = text.index(after: i)
            let next = after == text.endIndex ? nil : text[after]
            length += 1

            // Do not count trailing whitespace against the budget. If the
            // first token alone is too long, wait until its real end is known.
            if c == "(", i > text.startIndex, text[text.index(before: i)].isWhitespace,
               length - 1 <= maxSegmentChars { clause = i }
            if length > maxSegmentChars, !c.isWhitespace, let cut = clause ?? space ?? abbreviationSpace {
                return cut
            }
            if c.isWhitespace { tokenStart = after; continue }

            if next?.isWhitespace == true || (next == nil && final) {
                let core = text[tokenStart...i].dropLast(while: { "\"'”’)]}".contains($0) })
                let protected = Self.isAbbreviation(core)
                if !protected, let end = core.last, ".!?…".contains(end) { return after }
                if length > maxSegmentChars { return after }
                if protected { abbreviationSpace = after } else { space = after }
            }
            if ",;:—–)".contains(c), let next {
                // Commas and colons inside numbers (1,000; 2:3) aren't clauses.
                if (c == "," || c == ":"), next.isNumber, i > text.startIndex,
                   text[text.index(before: i)].isNumber { continue }
                if length > maxSegmentChars { return after }
                clause = after
            }
        }
        return final ? text.endIndex : nil
    }

    private static func isAbbreviation(_ token: Substring) -> Bool {
        guard token.last == "." else { return false }
        let word = String(token.drop(while: { "\"'“‘([{".contains($0) }))
        return word.lowercased() == "eq." || KokoroAbbreviations.isProtectedBoundaryToken(word)
    }
}

private extension Substring {
    func dropLast(while predicate: (Character) -> Bool) -> Substring {
        var end = endIndex
        while end > startIndex, predicate(self[index(before: end)]) {
            formIndex(before: &end)
        }
        return self[..<end]
    }
}
