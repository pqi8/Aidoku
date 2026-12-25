//
//  ComicTranslationHardeningTests.swift
//  AidokuTests
//
//  Created by Aidoku Contributors on 12/25/26.
//

@testable import Aidoku
import CryptoKit
import Foundation
import Testing

@Suite struct ComicTranslationHardeningTests {
    private actor ExecutionOrderRecorder {
        private(set) var events: [String] = []

        func record(_ event: String) {
            events.append(event)
        }
    }

    private actor AsyncSignal {
        private var isSignaled = false
        private var waiters: [CheckedContinuation<Void, Never>] = []

        func wait() async {
            if isSignaled { return }
            await withCheckedContinuation { continuation in
                if isSignaled {
                    continuation.resume()
                } else {
                    waiters.append(continuation)
                }
            }
        }

        func signal() {
            isSignaled = true
            let pending = waiters
            waiters.removeAll()
            for waiter in pending {
                waiter.resume()
            }
        }
    }

    @available(iOS 18.0, *)
    @Test("ComicTranslationQueue promotes queued preload tickets to visible priority and preempts earlier preloads")
    func queuePromotesPreloadToVisible() async throws {
        let queue = ComicTranslationQueue()
        let recorder = ExecutionOrderRecorder()
        let holderStarted = AsyncSignal()
        let releaseHolder = AsyncSignal()

        let holderTask = Task {
            try await queue.withPermit(priority: .preload) {
                await holderStarted.signal()
                await releaseHolder.wait()
                await recorder.record("holder")
            }
        }
        await holderStarted.wait()

        let preloadATicket = UUID()
        let preloadBTicket = UUID()

        let taskA = Task {
            try await queue.withPermit(priority: .preload, ticketID: preloadATicket) {
                await recorder.record("preload-A")
            }
        }
        try await Task.sleep(for: .milliseconds(15))

        let taskB = Task {
            try await queue.withPermit(priority: .preload, ticketID: preloadBTicket) {
                await recorder.record("preload-B-promoted")
            }
        }
        try await Task.sleep(for: .milliseconds(15))

        await queue.promote(ticketID: preloadBTicket, to: .visible)
        await releaseHolder.signal()

        try await holderTask.value
        try await taskA.value
        try await taskB.value

        let events = await recorder.events
        #expect(events == ["holder", "preload-B-promoted", "preload-A"])
    }

    @available(iOS 18.0, *)
    @Test("ComicTranslationQueue honors priority promotions recorded before acquire runs")
    func queueHonorsEarlyTicketPromotion() async throws {
        let queue = ComicTranslationQueue()
        let recorder = ExecutionOrderRecorder()
        let holderStarted = AsyncSignal()
        let releaseHolder = AsyncSignal()

        let holderTask = Task {
            try await queue.withPermit(priority: .preload) {
                await holderStarted.signal()
                await releaseHolder.wait()
                await recorder.record("holder")
            }
        }
        await holderStarted.wait()

        let normalPreloadTask = Task {
            try await queue.withPermit(priority: .preload) {
                await recorder.record("normal-preload")
            }
        }
        try await Task.sleep(for: .milliseconds(15))

        let earlyTicket = UUID()
        await queue.promote(ticketID: earlyTicket, to: .visible)
        let promotedTask = Task {
            try await queue.withPermit(priority: .preload, ticketID: earlyTicket) {
                await recorder.record("early-promoted")
            }
        }
        try await Task.sleep(for: .milliseconds(15))

        await releaseHolder.signal()

        try await holderTask.value
        try await normalPreloadTask.value
        try await promotedTask.value

        let events = await recorder.events
        #expect(events == ["holder", "early-promoted", "normal-preload"])
    }

    @available(iOS 18.0, *)
    @Test("ComicTranslationInFlightStore promotes coalesced visible waiters and cancels displaced tasks on forceRefresh")
    func inFlightStorePromotesCoalescedAndCancelsDisplaced() async throws {
        let queue = ComicTranslationQueue()
        let store = ComicTranslationInFlightStore()
        let recorder = ExecutionOrderRecorder()
        let holderStarted = AsyncSignal()
        let releaseHolder = AsyncSignal()

        let holderTask = Task {
            try await queue.withPermit(priority: .preload) {
                await holderStarted.signal()
                await releaseHolder.wait()
                await recorder.record("holder")
            }
        }
        await holderStarted.wait()

        let firstPreload = await store.acquireOrStart(
            cacheKey: "page-0",
            priority: .preload,
            forceRefresh: false,
            queue: queue
        ) { ticketID in
            try await queue.withPermit(priority: .preload, ticketID: ticketID) {
                await recorder.record("page-0")
                return PageTranslationResult(
                    cacheKey: "page-0",
                    engineId: "mock",
                    sourceLanguage: "ko",
                    targetLanguage: "en",
                    bubbles: [],
                    createdAt: Date()
                )
            }
        }
        try await Task.sleep(for: .milliseconds(15))

        let secondPreload = await store.acquireOrStart(
            cacheKey: "page-1",
            priority: .preload,
            forceRefresh: false,
            queue: queue
        ) { ticketID in
            try await queue.withPermit(priority: .preload, ticketID: ticketID) {
                await recorder.record("page-1")
                return PageTranslationResult(
                    cacheKey: "page-1",
                    engineId: "mock",
                    sourceLanguage: "ko",
                    targetLanguage: "en",
                    bubbles: [],
                    createdAt: Date()
                )
            }
        }
        try await Task.sleep(for: .milliseconds(15))

        let visibleCoalesced = await store.acquireOrStart(
            cacheKey: "page-1",
            priority: .visible,
            forceRefresh: false,
            queue: queue
        ) { _ in
            Issue.record("Coalesced waiter should not launch a duplicate operation")
            throw CancellationError()
        }
        #expect(visibleCoalesced.didCoalesce)
        #expect(visibleCoalesced.token == secondPreload.token)

        await releaseHolder.signal()

        try await holderTask.value
        _ = try await firstPreload.task.value
        _ = try await secondPreload.task.value
        _ = try await visibleCoalesced.task.value

        #expect(await recorder.events == ["holder", "page-1", "page-0"])

        // Force refresh cancels any displaced stale in-flight entry immediately.
        let displacedStarted = AsyncSignal()
        let staleLease = await store.acquireOrStart(
            cacheKey: "page-refresh",
            priority: .preload,
            forceRefresh: false,
            queue: queue
        ) { _ in
            await displacedStarted.signal()
            try await Task.sleep(for: .seconds(5))
            return PageTranslationResult(
                cacheKey: "page-refresh",
                engineId: "stale",
                sourceLanguage: "ko",
                targetLanguage: "en",
                bubbles: [],
                createdAt: Date()
            )
        }
        await displacedStarted.wait()

        let freshLease = await store.acquireOrStart(
            cacheKey: "page-refresh",
            priority: .visible,
            forceRefresh: true,
            queue: queue
        ) { _ in
            PageTranslationResult(
                cacheKey: "page-refresh",
                engineId: "fresh",
                sourceLanguage: "ko",
                targetLanguage: "en",
                bubbles: [],
                createdAt: Date()
            )
        }
        #expect(!freshLease.didCoalesce)
        #expect(freshLease.token != staleLease.token)

        await #expect(throws: CancellationError.self) {
            _ = try await staleLease.task.value
        }
        let freshResult = try await freshLease.task.value
        #expect(freshResult.engineId == "fresh")
    }

    @Test("LlamaCPPRuntime matches split and multi-byte stop sequences in tail window and preserves valid UTF-8")
    func llamaStopSequenceTailMatchingAndUTF8Decode() {
        let stopStrings = [
            "<turn|>",
            "<eos>",
            "<\u{FF5C}hy_EOT\u{FF5C}>"
        ]
        let stops = stopStrings.map { Array($0.utf8) }
        let maxStopLen = stops.map(\.count).max() ?? 0

        // 1. Stop sequence split across consecutive token pieces.
        var streamBytes = Array("Wait a second!<tu".utf8)
        let firstHit = LlamaCPPRuntime.earliestStopMatchIndex(
            in: streamBytes,
            previousByteCount: 0,
            stopSequences: stops,
            maxStopLength: maxStopLen
        )
        #expect(firstHit == nil)

        let prevCount = streamBytes.count
        streamBytes.append(contentsOf: Array("rn|>trailing".utf8))
        let splitHit = LlamaCPPRuntime.earliestStopMatchIndex(
            in: streamBytes,
            previousByteCount: prevCount,
            stopSequences: stops,
            maxStopLength: maxStopLen
        )
        #expect(splitHit == Array("Wait a second!".utf8).count)
        if let splitHit {
            #expect(LlamaCPPRuntime.decodeUTF8(Array(streamBytes[..<splitHit])) == "Wait a second!")
        }

        // 2. Multiple stop sequences in one piece always return the earliest offset.
        let multiBytes = Array("Hi!<eos><turn|>".utf8)
        let earliestHit = LlamaCPPRuntime.earliestStopMatchIndex(
            in: multiBytes,
            previousByteCount: 0,
            stopSequences: stops,
            maxStopLength: maxStopLen
        )
        #expect(earliestHit == Array("Hi!".utf8).count)

        // 3. Multi-byte UTF-8 stop token preceded by non-ASCII dialogue.
        let hyMTBytes = Array("¡Hola!<\u{FF5C}hy_EOT\u{FF5C}>extra".utf8)
        let hyMTHit = LlamaCPPRuntime.earliestStopMatchIndex(
            in: hyMTBytes,
            previousByteCount: 0,
            stopSequences: stops,
            maxStopLength: maxStopLen
        )
        #expect(hyMTHit == Array("¡Hola!".utf8).count)
        if let hyMTHit {
            #expect(LlamaCPPRuntime.decodeUTF8(Array(hyMTBytes[..<hyMTHit])) == "¡Hola!")
        }

        // 4. Incomplete trailing UTF-8 sequence is trimmed cleanly; interior invalid byte keeps non-ASCII text.
        let koreanBytes = Array("안녕".utf8)
        let truncatedTrailing = Array(koreanBytes.dropLast())
        #expect(LlamaCPPRuntime.decodeUTF8(truncatedTrailing) == "안")

        let interiorMalformed: [UInt8] = Array("¡Sí".utf8) + [0xFF] + Array("!".utf8)
        let decodedMalformed = LlamaCPPRuntime.decodeUTF8(interiorMalformed)
        #expect(decodedMalformed.contains("¡Sí"))
        #expect(decodedMalformed.contains("!"))
    }

    @Test("ComicTranslationCache hasResult checks disk without warming memory LRU and makeCacheKey matches SHA-256")
    func cacheHasResultAndFastHexKey() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicCacheHardening-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let key = ComicTranslationCache.makeCacheKey(
            pageIdentifier: "src|ch1|0|https://example.com/0.jpg",
            engineId: "local-gguf-gemma4",
            sourceLanguage: "ko",
            targetLanguage: "en"
        )
        let expectedPayload = "v6|ko|en|local-gguf-gemma4|src|ch1|0|https://example.com/0.jpg"
        let expectedKey = SHA256.hash(data: Data(expectedPayload.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
        #expect(key == expectedKey)

        let writerCache = ComicTranslationCache(directoryURL: tempDir)
        let entry = PageTranslationResult(
            cacheKey: key,
            engineId: "local-gguf-gemma4",
            sourceLanguage: "ko",
            targetLanguage: "en",
            bubbles: [],
            createdAt: Date(timeIntervalSince1970: 1_700_000_000)
        )
        await writerCache.store(entry)

        // Fresh reader instance sees disk entry via hasResult without populating RAM snapshot.
        let readerCache = ComicTranslationCache(directoryURL: tempDir)
        #expect(await readerCache.hasResult(forKey: key))
        #expect(readerCache.cachedResultInMemory(forKey: key) == nil)
        #expect(await readerCache.result(forKey: key) == entry)
        #expect(readerCache.cachedResultInMemory(forKey: key) == entry)

        await readerCache.remove(forKey: key)
        #expect(await !readerCache.hasResult(forKey: key))
    }

    @available(iOS 18.0, *)
    @Test("ComicSeriesGlossary isolates long shared-prefix keys and extracts multi-word honorifics")
    func seriesGlossaryCollisionFreePersistenceAndHonorifics() async {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicGlossaryHardening-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let longPrefix = "https://scanlation.example.com/" + String(repeating: "segment-", count: 12)
        let keyA = "\(longPrefix)series-alpha"
        let keyB = "\(longPrefix)series-beta"
        #expect(ComicSeriesGlossary.storageFilename(forKey: keyA) != ComicSeriesGlossary.storageFilename(forKey: keyB))
        #expect(ComicSeriesGlossary.storageFilename(forKey: "src/one") != ComicSeriesGlossary.storageFilename(forKey: "src:one"))

        let writer = ComicSeriesGlossary(directoryURL: tempDir)
        await writer.recordTranslatedLines(
            ["Listen up, Team Leader!", "Are you okay, Haena?", "Wait for me, Haena."],
            forSeriesKey: keyA
        )
        await writer.recordTranslatedLines(
            ["Bow before Your Highness!", "Come here, Minho.", "Stop it, Minho!"],
            forSeriesKey: keyB
        )

        let reader = ComicSeriesGlossary(directoryURL: tempDir)
        let termsA = await reader.terms(forSeriesKey: keyA)
        let termsB = await reader.terms(forSeriesKey: keyB)

        #expect(termsA.contains("Team Leader"))
        #expect(termsA.contains("Haena"))
        #expect(!termsA.contains("Minho"))
        #expect(!termsA.contains("Your Highness"))

        #expect(termsB.contains("Your Highness"))
        #expect(termsB.contains("Minho"))
        #expect(!termsB.contains("Haena"))
        #expect(!termsB.contains("Team Leader"))
    }

    @available(iOS 18.0, *)
    @Test("TranslationTelemetryLogger bounds on-disk spool and survives concurrent clearPending during upload")
    func telemetryBoundedSpoolAndReentrancySafeFlush() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("TelemetryHardening-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let uploadStarted = AsyncSignal()
        let resumeUpload = AsyncSignal()
        let onlineNetwork = TranslationSyncNetworkState(
            isSatisfied: true,
            usesWiFi: true,
            usesWiredEthernet: false,
            usesCellular: false,
            usesOther: false,
            hasTailscaleInterface: false
        )

        let logger = TranslationTelemetryLogger(
            spoolDirectoryURL: tempDir,
            transport: { request in
                let url = request.url!
                if url.path.hasSuffix("/healthz") {
                    let http = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: nil)!
                    return (Data(#"{"ok":true,"telemetry":true}"#.utf8), http)
                }
                await uploadStarted.signal()
                await resumeUpload.wait()
                let http = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: nil)!
                return (Data(#"{"ok":true}"#.utf8), http)
            },
            networkProvider: { onlineNetwork },
            tailscaleURLProvider: { "" },
            homeLANURLProvider: { "http://192.168.50.77:11436" },
            enabledProvider: { true },
            enableSystemMonitors: false,
            maxSpoolEvents: 3
        )

        for idx in 0..<5 {
            await logger.recordFlagIssue(
                chapterKey: "src|ch1",
                pageIdentifier: "src|ch1|\(idx)|https://example.com/\(idx).jpg",
                pageIndex: idx,
                engineId: "mock",
                reason: .wrongTranslation
            )
        }

        // Both memory and on-disk JSONL must stay bounded at maxSpoolEvents (3).
        #expect(await logger.status().pendingCount == 3)
        let spoolFile = tempDir.appendingPathComponent("pending.jsonl")
        let spoolText = try String(contentsOf: spoolFile, encoding: .utf8)
        let lineCount = spoolText.split(whereSeparator: \.isNewline).count
        #expect(lineCount == 3)

        // Concurrent clearPending() during an in-flight upload must not trap on removeFirst.
        let flushTask = Task {
            await logger.flushPending(force: true)
        }
        await uploadStarted.wait()
        await logger.clearPending()
        await resumeUpload.signal()

        let uploaded = await flushTask.value
        #expect(uploaded == 3)
        #expect(await logger.status().pendingCount == 0)
    }

    @Test("RemoteLLMServerManager ignores stale overlapping refresh responses and tracks active refresh count")
    @MainActor
    func remoteServerManagerOverlappingRefreshGuard() async {
        let slowStarted = AsyncSignal()
        let finishSlow = AsyncSignal()

        let manager = RemoteLLMServerManager { baseURL, _, _ in
            if baseURL.contains("slow") {
                await slowStarted.signal()
                await finishSlow.wait()
                return [RemoteLLMModelInfo(name: "stale-model", sizeBytes: nil, parameterSize: nil)]
            }
            return [RemoteLLMModelInfo(name: "fresh-model", sizeBytes: nil, parameterSize: nil)]
        }

        let slowTask = Task {
            await manager.refreshModels(serverURL: "http://slow.local:11434")
        }
        await slowStarted.wait()
        #expect(manager.isRefreshing)

        let fastResult = await manager.refreshModels(serverURL: "http://fast.local:11434")
        #expect(fastResult.map(\.name) == ["fresh-model"])
        #expect(manager.availableModels.map(\.name) == ["fresh-model"])
        #expect(manager.isReachable == true)
        #expect(manager.isRefreshing)

        await finishSlow.signal()
        _ = await slowTask.value

        #expect(!manager.isRefreshing)
        #expect(manager.availableModels.map(\.name) == ["fresh-model"])
        #expect(manager.isReachable == true)
        #expect(manager.lastError == nil)
    }
}
