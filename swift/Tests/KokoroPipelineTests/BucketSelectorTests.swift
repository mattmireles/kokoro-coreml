import XCTest
@testable import KokoroPipeline

/// `selectBucket` decides which acoustic bucket a line pays for. With only the
/// starter bundle's 15 s bucket every line is padded to 15 s; with the full
/// bundle a short line must land in the 3 s bucket.
final class BucketSelectorTests: XCTestCase {
    private let full = [3, 7, 10, 15, 30]

    func testPicksSmallestBucketThatFits() {
        XCTAssertEqual(selectBucket(totalSeconds: 1.3, availableBuckets: full), 3)
        XCTAssertEqual(selectBucket(totalSeconds: 3.0, availableBuckets: full), 3)
        XCTAssertEqual(selectBucket(totalSeconds: 4.3, availableBuckets: full), 7)
        XCTAssertEqual(selectBucket(totalSeconds: 9.9, availableBuckets: full), 10)
        XCTAssertEqual(selectBucket(totalSeconds: 14.2, availableBuckets: full), 15)
        XCTAssertEqual(selectBucket(totalSeconds: 16.1, availableBuckets: full), 30)
    }

    /// The contract is bucket >= ceil(seconds): 3.01 s does not fit 3 s.
    func testFractionalSecondRoundsUp() {
        XCTAssertEqual(selectBucket(totalSeconds: 3.01, availableBuckets: full), 7)
    }

    func testOrderOfAvailableBucketsDoesNotMatter() {
        XCTAssertEqual(selectBucket(totalSeconds: 2, availableBuckets: [30, 3, 15, 7, 10]), 3)
    }

    /// Starter bundle: one bucket, so every line uses it.
    func testStarterBundleUsesItsOnlyBucket() {
        XCTAssertEqual(selectBucket(totalSeconds: 1.3, availableBuckets: [15]), 15)
        XCTAssertEqual(selectBucket(totalSeconds: 14.9, availableBuckets: [15]), 15)
    }

    func testFallsBackToLargestAndHandlesEmpty() {
        XCTAssertEqual(selectBucket(totalSeconds: 45, availableBuckets: full), 30)
        XCTAssertNil(selectBucket(totalSeconds: 2, availableBuckets: []))
    }
}
