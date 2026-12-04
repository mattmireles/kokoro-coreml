import XCTest
@testable import KokoroTTS

final class SpeechSegmentSplitterTests: XCTestCase {
    func testDeltasCommitOnlyConfirmedSentencesAndFinishOnce() {
        var splitter = SpeechSegmentSplitter()
        XCTAssertEqual(splitter.appendDelta("  Pi is 3."), [])
        XCTAssertEqual(splitter.appendDelta("14, e."), [])
        XCTAssertEqual(splitter.appendDelta("g. in Eq. No. 2."), [])
        XCTAssertEqual(splitter.appendDelta(" Next?  Yes…\nPart"), ["Pi is 3.14, e.g. in Eq. No. 2.", "Next?", "Yes…"])
        XCTAssertEqual(splitter.finish(), ["Part"])
        XCTAssertEqual(splitter.finish(), [])
        XCTAssertEqual(splitter.appendDelta("New stream! "), ["New stream!"])
    }

    func testAbbreviationsAndQuotesSurviveEveryDeltaSeam() {
        let source = "Mr. Ames vs. Mrs. Lee. Dr. Jones said, “Use i.e. or e.g. here.” Wait… Okay!"
        let expected = ["Mr. Ames vs. Mrs. Lee.", "Dr. Jones said, “Use i.e. or e.g. here.”", "Wait…", "Okay!"]
        XCTAssertEqual(SpeechSegmentSplitter.split(source), expected)
        for seam in source.indices {
            var splitter = SpeechSegmentSplitter()
            let left = splitter.appendDelta(String(source[..<seam]))
            let right = splitter.appendDelta(String(source[seam...]))
            XCTAssertEqual(left + right + splitter.finish(), expected)
        }
    }

    func testLongSentencePrefersClauseThenSpace() {
        for mark in [",", ";", ":", "—", "–", ")"] {
            XCTAssertEqual(SpeechSegmentSplitter.split("one\(mark) two three four", maxChars: 13), ["one\(mark)", "two three", "four"])
        }
        XCTAssertEqual(SpeechSegmentSplitter.split("one two three", maxChars: 8), ["one two", "three"])
        XCTAssertEqual(SpeechSegmentSplitter.split("abc (one two three)", maxChars: 12), ["abc", "(one two", "three)"])
        XCTAssertEqual(SpeechSegmentSplitter.split("Meet Dr. Smith now", maxChars: 9), ["Meet", "Dr. Smith", "now"])
    }

    func testNumericPunctuationNeverBecomesALengthBreak() {
        for token in ["3.1415", "1,000.50", "7:30", "3.14×10⁻²"] {
            var splitter = SpeechSegmentSplitter(maxSegmentChars: 3)
            var segments: [String] = []
            for c in "pi \(token) now" { segments += splitter.appendDelta(String(c)) }
            XCTAssertEqual(segments + splitter.finish(), ["pi", token, "now"])
        }
    }

    func testBoundedSegmentsEmitBeforeSentenceFinishes() {
        var splitter = SpeechSegmentSplitter(maxSegmentChars: 9)
        XCTAssertEqual(splitter.appendDelta("one, two th"), ["one,"])
        XCTAssertEqual(splitter.appendDelta("ree four"), ["two three"])
        XCTAssertEqual(splitter.finish(), ["four"])
    }

    func testOnlyIndivisibleTokensMayExceedDefaultLimit() {
        let giant = String(repeating: "é", count: 200)
        let text = String(repeating: "word ", count: 120) + giant + " end"
        let segments = SpeechSegmentSplitter.split(text)
        XCTAssertTrue(segments.allSatisfy { $0 == giant || $0.count <= 160 })
        XCTAssertEqual(segments.joined(separator: " "), text)
        XCTAssertEqual(SpeechSegmentSplitter.split(" \t\n "), [])
        XCTAssertEqual(SpeechSegmentSplitter.split("👩🏽‍💻 hi", maxChars: 0), ["👩🏽‍💻", "hi"])
    }
}
