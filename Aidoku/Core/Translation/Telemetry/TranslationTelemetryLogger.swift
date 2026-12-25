//
//  TranslationTelemetryLogger.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/06/26.
//

import Darwin
import Foundation
import Network
import UIKit

struct TranslationChapterMetadata: Codable, Equatable, Sendable {
    let sourceId: String
    let mangaId: String
    let mangaTitle: String
    let chapterId: String
    let chapterTitle: String?
    let chapterNumber: Float?
    let chapterLanguage: String?
    let chapterURL: String?
}

struct TranslationBubbleLog: Codable, Equatable, Sendable {
    let id: Int
    let rawOCRText: String
    let normalizedText: String
    let translatedText: String
    let normalizedRect: NormalizedRect
    let isArtworkBackdrop: Bool
    let sourceLanguage: String
}

enum TranslationTelemetryEventKind: String, Codable, Equatable, Sendable {
    case pageTranslation = "page_translation"
    case retranslatePage = "retranslate_page"
    case engineSwitch = "engine_switch"
    case languageOverride = "language_override"
    case flagIssue = "flag_issue"
}

enum TranslationIssueReason: String, CaseIterable, Codable, Equatable, Sendable {
    case wrongTranslation = "wrong_translation"
    case badOCR = "bad_ocr"
    case wrongPronounOrContext = "wrong_pronoun_or_context"
    case untranslatedSource = "untranslated_source"

    var localizedTitle: String {
        switch self {
            case .wrongTranslation:
                NSLocalizedString("TRANSLATION_FLAG_WRONG_TRANSLATION")
            case .badOCR:
                NSLocalizedString("TRANSLATION_FLAG_BAD_OCR")
            case .wrongPronounOrContext:
                NSLocalizedString("TRANSLATION_FLAG_WRONG_CONTEXT")
            case .untranslatedSource:
                NSLocalizedString("TRANSLATION_FLAG_UNTRANSLATED")
        }
    }
}

struct TranslationTelemetryEvent: Codable, Equatable, Sendable {
    let eventId: String
    let kind: TranslationTelemetryEventKind
    let timestamp: Date
    let appVersion: String
    let chapterKey: String
    let pageIdentifier: String?
    let pageIndex: Int?
    let imageURL: String?
    let metadata: TranslationChapterMetadata?
    let engineId: String?
    let previousEngineId: String?
    let sourceLanguage: String?
    let targetLanguage: String?
    let latencyMs: Int?
    let previousBubbles: [String]?
    let bubbles: [TranslationBubbleLog]?
    let flagReason: String?
    let note: String?
}

struct TranslationSyncNetworkState: Equatable, Sendable {
    let isSatisfied: Bool
    let usesWiFi: Bool
    let usesWiredEthernet: Bool
    let usesCellular: Bool
    let usesOther: Bool
    let hasTailscaleInterface: Bool

    var isWiFiOrEthernet: Bool {
        usesWiFi || usesWiredEthernet
    }

    var isTailscaleAvailable: Bool {
        isSatisfied && (hasTailscaleInterface || usesOther)
    }
}

enum TranslationSyncRoute: Equatable, Sendable {
    case tailscale(candidates: [URL])
    case homeLAN(candidates: [URL])
    case waitingForTailscaleOrHomeNetwork

    var displayLabel: String {
        switch self {
            case .tailscale:
                NSLocalizedString("TRANSLATION_TELEMETRY_ROUTE_TAILSCALE")
            case .homeLAN:
                NSLocalizedString("TRANSLATION_TELEMETRY_ROUTE_HOME_LAN")
            case .waitingForTailscaleOrHomeNetwork:
                NSLocalizedString("TRANSLATION_TELEMETRY_ROUTE_WAITING")
        }
    }

    var candidates: [URL] {
        switch self {
            case let .tailscale(urls), let .homeLAN(urls):
                urls
            case .waitingForTailscaleOrHomeNetwork:
                []
        }
    }
}

struct TranslationTelemetryStatus: Equatable, Sendable {
    let pendingCount: Int
    let route: TranslationSyncRoute
    let isSyncing: Bool
    let lastSyncedAt: Date?
    let lastSyncRouteLabel: String?
    let lastUploadedCount: Int
    let lastError: String?
}

enum TranslationTailscaleDetector {
    /// Tailscale IPv4 CGNAT range: 100.64.0.0/10 (100.64.0.0 – 100.127.255.255).
    static func isTailscaleIPv4(_ hostOrderIPv4: UInt32) -> Bool {
        (hostOrderIPv4 & 0xFFC0_0000) == 0x6440_0000
    }

    /// Tailscale IPv6 ULA prefix: fd7a:115c:a1e0::/48.
    static func isTailscaleIPv6(_ bytes: [UInt8]) -> Bool {
        guard bytes.count >= 6 else { return false }
        return bytes[0] == 0xFD
            && bytes[1] == 0x7A
            && bytes[2] == 0x11
            && bytes[3] == 0x5C
            && bytes[4] == 0xA1
            && bytes[5] == 0xE0
    }

    /// Inspects active network interfaces for a running `utun*` interface carrying a Tailscale IPv4 or IPv6 address.
    static func hasActiveTailscaleInterface() -> Bool {
        var ifaddrPointer: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddrPointer) == 0, let firstAddr = ifaddrPointer else {
            return false
        }
        defer { freeifaddrs(ifaddrPointer) }

        var cursor: UnsafeMutablePointer<ifaddrs>? = firstAddr
        while let current = cursor {
            defer { cursor = current.pointee.ifa_next }

            let flags = Int32(current.pointee.ifa_flags)
            guard (flags & IFF_UP) != 0, (flags & IFF_RUNNING) != 0 else { continue }
            guard let namePtr = current.pointee.ifa_name else { continue }
            let name = String(cString: namePtr)
            guard name.hasPrefix("utun") else { continue }
            guard let addr = current.pointee.ifa_addr else { continue }

            let family = Int32(addr.pointee.sa_family)
            if family == AF_INET {
                let sin = addr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                let hostOrder = UInt32(bigEndian: sin.sin_addr.s_addr)
                if isTailscaleIPv4(hostOrder) {
                    return true
                }
            } else if family == AF_INET6 {
                let sin6 = addr.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee }
                var rawAddr = sin6.sin6_addr
                let bytes = withUnsafeBytes(of: &rawAddr) { Array($0) }
                if isTailscaleIPv6(bytes) {
                    return true
                }
            }
        }
        return false
    }

    /// Resolves upload route and ordered endpoint URLs:
    /// 1. Tailscale active -> Tailscale URL first (if set), then Home LAN URL (works via Tailscale subnet router).
    /// 2. Home Wi-Fi/Ethernet (no Tailscale) -> Home LAN URL only (caller probes `/healthz` first).
    /// 3. Cellular-only without Tailscale or offline -> waits without attempting network requests.
    static func resolveRoute(
        network: TranslationSyncNetworkState,
        tailscaleURLString: String,
        homeLANURLString: String
    ) -> TranslationSyncRoute {
        guard network.isSatisfied else {
            return .waitingForTailscaleOrHomeNetwork
        }

        let trimmedTailscale = tailscaleURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        let tailscaleURL = trimmedTailscale.isEmpty
            ? nil
            : URL(string: LocalLLMModel.normalizedServerBaseURL(trimmedTailscale))
        let homeURL = URL(string: LocalLLMModel.normalizedServerBaseURL(homeLANURLString))

        if network.hasTailscaleInterface {
            var candidates: [URL] = []
            if let tailscaleURL {
                candidates.append(tailscaleURL)
            }
            if let homeURL, !candidates.contains(homeURL) {
                candidates.append(homeURL)
            }
            return candidates.isEmpty ? .waitingForTailscaleOrHomeNetwork : .tailscale(candidates: candidates)
        }

        if network.usesOther, let tailscaleURL {
            var candidates = [tailscaleURL]
            if network.isWiFiOrEthernet, let homeURL, !candidates.contains(homeURL) {
                candidates.append(homeURL)
            }
            return .tailscale(candidates: candidates)
        }

        if network.isWiFiOrEthernet, let homeURL {
            return .homeLAN(candidates: [homeURL])
        }

        return .waitingForTailscaleOrHomeNetwork
    }
}

/// Spools live comic translation records & feedback locally and syncs them to the Mac collector
/// automatically over Tailscale when available, otherwise waiting for the Home LAN.
@available(iOS 18.0, *)
actor TranslationTelemetryLogger {
    typealias Transport = @Sendable (URLRequest) async throws -> (Data, HTTPURLResponse)

    static let shared = TranslationTelemetryLogger()

    static let maxSpoolEvents = 5_000
    static let uploadBatchSize = 50
    private static let debounceNanoseconds: UInt64 = 2_000_000_000
    private static let retryBackoffSeconds: TimeInterval = 60

    private let spoolFileURL: URL
    private let maxSpoolEventsLimit: Int
    private let transport: Transport
    private let networkProvider: @Sendable () -> TranslationSyncNetworkState
    private let tailscaleURLProvider: @Sendable () -> String
    private let homeLANURLProvider: @Sendable () -> String
    private let enabledProvider: @Sendable () -> Bool

    private var chapterMetadata: [String: TranslationChapterMetadata] = [:]
    private var chapterMetadataOrder: [String] = []
    private var currentNetworkState: TranslationSyncNetworkState
    private var pendingEvents: [TranslationTelemetryEvent] = []
    private var didLoadSpool = false
    private var isSyncing = false
    private var scheduledFlushTask: Task<Void, Never>?
    private var backoffUntil: Date?
    private var lastSyncedAt: Date?
    private var lastSyncRouteLabel: String?
    private var lastUploadedCount = 0
    private var lastError: String?

    private let pathMonitor: NWPathMonitor?
    private let pathMonitorQueue: DispatchQueue?
    private nonisolated(unsafe) var lifecycleObservers: [NSObjectProtocol] = []

    private let encoder: JSONEncoder = {
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        return enc
    }()

    private let decoder: JSONDecoder = {
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return dec
    }()

    private static let defaultSession: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 3.5
        config.timeoutIntervalForResource = 12
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: config)
    }()

    init(
        spoolDirectoryURL: URL? = nil,
        transport: Transport? = nil,
        networkProvider: (@Sendable () -> TranslationSyncNetworkState)? = nil,
        tailscaleURLProvider: (@Sendable () -> String)? = nil,
        homeLANURLProvider: (@Sendable () -> String)? = nil,
        enabledProvider: (@Sendable () -> Bool)? = nil,
        enableSystemMonitors: Bool = true,
        maxSpoolEvents: Int = TranslationTelemetryLogger.maxSpoolEvents
    ) {
        let dir: URL
        if let spoolDirectoryURL {
            dir = spoolDirectoryURL
        } else {
            let cachesURL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            dir = cachesURL.appendingPathComponent("TranslationTelemetry", isDirectory: true)
        }
        self.spoolFileURL = dir.appendingPathComponent("pending.jsonl")
        self.maxSpoolEventsLimit = max(1, maxSpoolEvents)

        self.transport = transport ?? { request in
            let (data, response) = try await Self.defaultSession.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw URLError(.badServerResponse)
            }
            return (data, http)
        }

        self.tailscaleURLProvider = tailscaleURLProvider ?? {
            AppSettings.translation.telemetryTailscaleURL.get()
        }
        self.homeLANURLProvider = homeLANURLProvider ?? {
            AppSettings.translation.localModelServerURL.get()
        }
        self.enabledProvider = enabledProvider ?? {
            AppSettings.translation.telemetryEnabled.get()
        }

        if let networkProvider {
            self.networkProvider = networkProvider
            self.currentNetworkState = networkProvider()
            self.pathMonitor = nil
            self.pathMonitorQueue = nil
        } else {
            self.networkProvider = {
                TranslationSyncNetworkState(
                    isSatisfied: false,
                    usesWiFi: false,
                    usesWiredEthernet: false,
                    usesCellular: false,
                    usesOther: false,
                    hasTailscaleInterface: TranslationTailscaleDetector.hasActiveTailscaleInterface()
                )
            }
            self.currentNetworkState = TranslationSyncNetworkState(
                isSatisfied: false,
                usesWiFi: false,
                usesWiredEthernet: false,
                usesCellular: false,
                usesOther: false,
                hasTailscaleInterface: TranslationTailscaleDetector.hasActiveTailscaleInterface()
            )
            if enableSystemMonitors {
                let monitor = NWPathMonitor()
                let queue = DispatchQueue(label: "aidoku.translation.telemetry.network", qos: .utility)
                self.pathMonitor = monitor
                self.pathMonitorQueue = queue
            } else {
                self.pathMonitor = nil
                self.pathMonitorQueue = nil
            }
        }

        if enableSystemMonitors {
            Task { await self.startMonitors() }
        }
    }

    deinit {
        pathMonitor?.cancel()
        for observer in lifecycleObservers {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    func registerChapterMetadata(_ metadata: TranslationChapterMetadata, forChapterKey chapterKey: String) {
        guard !chapterKey.isEmpty else { return }
        chapterMetadata[chapterKey] = metadata
        chapterMetadataOrder.removeAll { $0 == chapterKey }
        chapterMetadataOrder.append(chapterKey)
        while chapterMetadataOrder.count > 24, !chapterMetadataOrder.isEmpty {
            let evicted = chapterMetadataOrder.removeFirst()
            chapterMetadata.removeValue(forKey: evicted)
        }
    }

    // swiftlint:disable:next function_parameter_count
    func recordPageTranslation(
        chapterKey: String,
        pageIdentifier: String,
        engineId: String,
        sourceLanguage: String,
        targetLanguage: String,
        latencyMs: Int,
        previousBubbles: [String],
        bubbles: [TranslationBubbleLog]
    ) {
        guard enabledProvider(), !bubbles.isEmpty else { return }
        let parsed = Self.parsePageIdentifier(pageIdentifier)
        let event = TranslationTelemetryEvent(
            eventId: UUID().uuidString,
            kind: .pageTranslation,
            timestamp: Date(),
            appVersion: Self.currentAppVersion,
            chapterKey: chapterKey,
            pageIdentifier: pageIdentifier,
            pageIndex: parsed.pageIndex,
            imageURL: parsed.imageURL,
            metadata: chapterMetadata[chapterKey],
            engineId: engineId,
            previousEngineId: nil,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            latencyMs: latencyMs,
            previousBubbles: previousBubbles,
            bubbles: bubbles,
            flagReason: nil,
            note: nil
        )
        enqueue(event)
    }

    func recordRetranslatePage(
        chapterKey: String,
        pageIdentifier: String?,
        pageIndex: Int?,
        engineId: String
    ) {
        guard enabledProvider(), !chapterKey.isEmpty else { return }
        let event = TranslationTelemetryEvent(
            eventId: UUID().uuidString,
            kind: .retranslatePage,
            timestamp: Date(),
            appVersion: Self.currentAppVersion,
            chapterKey: chapterKey,
            pageIdentifier: pageIdentifier,
            pageIndex: pageIndex,
            imageURL: pageIdentifier.flatMap { Self.parsePageIdentifier($0).imageURL },
            metadata: chapterMetadata[chapterKey],
            engineId: engineId,
            previousEngineId: nil,
            sourceLanguage: nil,
            targetLanguage: "en",
            latencyMs: nil,
            previousBubbles: nil,
            bubbles: nil,
            flagReason: nil,
            note: nil
        )
        enqueue(event)
    }

    func recordEngineSwitch(
        chapterKey: String,
        pageIndex: Int?,
        from previousEngineId: String,
        to newEngineId: String
    ) {
        guard enabledProvider(), !chapterKey.isEmpty, previousEngineId != newEngineId else { return }
        let event = TranslationTelemetryEvent(
            eventId: UUID().uuidString,
            kind: .engineSwitch,
            timestamp: Date(),
            appVersion: Self.currentAppVersion,
            chapterKey: chapterKey,
            pageIdentifier: nil,
            pageIndex: pageIndex,
            imageURL: nil,
            metadata: chapterMetadata[chapterKey],
            engineId: newEngineId,
            previousEngineId: previousEngineId,
            sourceLanguage: nil,
            targetLanguage: "en",
            latencyMs: nil,
            previousBubbles: nil,
            bubbles: nil,
            flagReason: nil,
            note: nil
        )
        enqueue(event)
    }

    func recordLanguageOverride(
        chapterKey: String,
        pageIndex: Int?,
        language: ComicSourceLanguage?,
        engineId: String
    ) {
        guard enabledProvider(), !chapterKey.isEmpty else { return }
        let event = TranslationTelemetryEvent(
            eventId: UUID().uuidString,
            kind: .languageOverride,
            timestamp: Date(),
            appVersion: Self.currentAppVersion,
            chapterKey: chapterKey,
            pageIdentifier: nil,
            pageIndex: pageIndex,
            imageURL: nil,
            metadata: chapterMetadata[chapterKey],
            engineId: engineId,
            previousEngineId: nil,
            sourceLanguage: language?.rawValue ?? "auto",
            targetLanguage: "en",
            latencyMs: nil,
            previousBubbles: nil,
            bubbles: nil,
            flagReason: nil,
            note: nil
        )
        enqueue(event)
    }

    func recordFlagIssue(
        chapterKey: String,
        pageIdentifier: String?,
        pageIndex: Int?,
        engineId: String,
        reason: TranslationIssueReason,
        note: String? = nil
    ) {
        guard !chapterKey.isEmpty else { return }
        let event = TranslationTelemetryEvent(
            eventId: UUID().uuidString,
            kind: .flagIssue,
            timestamp: Date(),
            appVersion: Self.currentAppVersion,
            chapterKey: chapterKey,
            pageIdentifier: pageIdentifier,
            pageIndex: pageIndex,
            imageURL: pageIdentifier.flatMap { Self.parsePageIdentifier($0).imageURL },
            metadata: chapterMetadata[chapterKey],
            engineId: engineId,
            previousEngineId: nil,
            sourceLanguage: nil,
            targetLanguage: "en",
            latencyMs: nil,
            previousBubbles: nil,
            bubbles: nil,
            flagReason: reason.rawValue,
            note: note
        )
        enqueue(event)
    }

    func status() -> TranslationTelemetryStatus {
        loadSpoolIfNeeded()
        refreshNetworkSnapshot()
        let route = resolveCurrentRoute()
        return TranslationTelemetryStatus(
            pendingCount: pendingEvents.count,
            route: route,
            isSyncing: isSyncing,
            lastSyncedAt: lastSyncedAt,
            lastSyncRouteLabel: lastSyncRouteLabel,
            lastUploadedCount: lastUploadedCount,
            lastError: lastError
        )
    }

    @discardableResult
    func flushPending(force: Bool = false) async -> Int {
        loadSpoolIfNeeded()
        guard !pendingEvents.isEmpty else { return 0 }
        guard !isSyncing else { return 0 }

        if !force, let backoffUntil, Date() < backoffUntil {
            return 0
        }

        refreshNetworkSnapshot()
        let route = resolveCurrentRoute()
        let candidates = route.candidates
        guard !candidates.isEmpty else {
            return 0
        }

        isSyncing = true
        defer { isSyncing = false }

        guard let activeBaseURL = await findReachableBaseURL(candidates: candidates) else {
            backoffUntil = Date().addingTimeInterval(Self.retryBackoffSeconds)
            if force {
                lastError = NSLocalizedString("TRANSLATION_TELEMETRY_SERVER_UNREACHABLE")
            }
            return 0
        }

        var uploadedTotal = 0
        while !pendingEvents.isEmpty {
            let batchCount = min(Self.uploadBatchSize, pendingEvents.count)
            let batch = Array(pendingEvents.prefix(batchCount))
            do {
                try await uploadBatch(batch, to: activeBaseURL)
                let uploadedIDs = Set(batch.map(\.eventId))
                pendingEvents.removeAll { uploadedIDs.contains($0.eventId) }
                persistSpool()
                uploadedTotal += batch.count
            } catch {
                backoffUntil = Date().addingTimeInterval(Self.retryBackoffSeconds)
                lastError = error.localizedDescription
                break
            }
        }

        if uploadedTotal > 0 {
            backoffUntil = nil
            lastSyncedAt = Date()
            lastSyncRouteLabel = route.displayLabel
            lastUploadedCount = uploadedTotal
            lastError = nil
        }

        return uploadedTotal
    }

    func clearPending() {
        loadSpoolIfNeeded()
        pendingEvents.removeAll()
        try? FileManager.default.removeItem(at: spoolFileURL)
        lastError = nil
    }

    static func parsePageIdentifier(_ identifier: String) -> (pageIndex: Int?, imageURL: String?) {
        let parts = identifier.split(separator: "|", maxSplits: 3, omittingEmptySubsequences: false)
        guard parts.count >= 3 else {
            return (nil, nil)
        }
        let index = Int(parts[2])
        let urlPart = parts.count >= 4 ? String(parts[3]) : nil
        let cleanedURL = (urlPart?.isEmpty == false) ? urlPart : nil
        return (index, cleanedURL)
    }
}

@available(iOS 18.0, *)
private extension TranslationTelemetryLogger {
    func startMonitors() {
        if let pathMonitor, let pathMonitorQueue {
            pathMonitor.pathUpdateHandler = { [weak self] path in
                let snapshot = TranslationSyncNetworkState(
                    isSatisfied: path.status == .satisfied,
                    usesWiFi: path.usesInterfaceType(.wifi),
                    usesWiredEthernet: path.usesInterfaceType(.wiredEthernet),
                    usesCellular: path.usesInterfaceType(.cellular),
                    usesOther: path.usesInterfaceType(.other),
                    hasTailscaleInterface: TranslationTailscaleDetector.hasActiveTailscaleInterface()
                )
                Task { await self?.handleNetworkPathChanged(snapshot) }
            }
            pathMonitor.start(queue: pathMonitorQueue)
        }

        let center = NotificationCenter.default
        let activeObs = center.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            Task { await self?.handleAppBecameActive() }
        }
        let bgObs = center.addObserver(
            forName: UIApplication.didEnterBackgroundNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            Task { await self?.handleAppEnteredBackground() }
        }
        lifecycleObservers = [activeObs, bgObs]
    }

    func handleNetworkPathChanged(_ state: TranslationSyncNetworkState) async {
        let previous = currentNetworkState
        currentNetworkState = state
        if state != previous {
            backoffUntil = nil
        }
        if !resolveCurrentRoute().candidates.isEmpty {
            _ = await flushPending(force: false)
        }
    }

    func handleAppBecameActive() async {
        backoffUntil = nil
        _ = await flushPending(force: false)
    }

    func handleAppEnteredBackground() async {
        loadSpoolIfNeeded()
        guard !pendingEvents.isEmpty else { return }
        let taskId = await MainActor.run {
            UIApplication.shared.beginBackgroundTask(withName: "AidokuTranslationTelemetryFlush")
        }
        defer {
            if taskId != .invalid {
                Task { @MainActor in
                    UIApplication.shared.endBackgroundTask(taskId)
                }
            }
        }
        _ = await flushPending(force: false)
    }

    func enqueue(_ event: TranslationTelemetryEvent) {
        loadSpoolIfNeeded()
        pendingEvents.append(event)
        var didTrim = false
        if pendingEvents.count > maxSpoolEventsLimit {
            let overflow = pendingEvents.count - maxSpoolEventsLimit
            pendingEvents.removeFirst(overflow)
            didTrim = true
        }
        if didTrim {
            persistSpool()
        } else {
            appendToSpoolFile(event)
        }
        scheduleDebouncedFlush()
    }

    func scheduleDebouncedFlush() {
        scheduledFlushTask?.cancel()
        scheduledFlushTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: Self.debounceNanoseconds)
            guard !Task.isCancelled else { return }
            _ = await self?.flushPending(force: false)
        }
    }

    func refreshNetworkSnapshot() {
        if pathMonitor == nil {
            currentNetworkState = networkProvider()
            return
        }
        let hasTS = TranslationTailscaleDetector.hasActiveTailscaleInterface()
        if let path = pathMonitor?.currentPath {
            currentNetworkState = TranslationSyncNetworkState(
                isSatisfied: path.status == .satisfied,
                usesWiFi: path.usesInterfaceType(.wifi),
                usesWiredEthernet: path.usesInterfaceType(.wiredEthernet),
                usesCellular: path.usesInterfaceType(.cellular),
                usesOther: path.usesInterfaceType(.other),
                hasTailscaleInterface: hasTS
            )
        } else {
            currentNetworkState = TranslationSyncNetworkState(
                isSatisfied: currentNetworkState.isSatisfied,
                usesWiFi: currentNetworkState.usesWiFi,
                usesWiredEthernet: currentNetworkState.usesWiredEthernet,
                usesCellular: currentNetworkState.usesCellular,
                usesOther: currentNetworkState.usesOther,
                hasTailscaleInterface: hasTS
            )
        }
    }

    func resolveCurrentRoute() -> TranslationSyncRoute {
        TranslationTailscaleDetector.resolveRoute(
            network: currentNetworkState,
            tailscaleURLString: tailscaleURLProvider(),
            homeLANURLString: homeLANURLProvider()
        )
    }

    func findReachableBaseURL(candidates: [URL]) async -> URL? {
        for baseURL in candidates {
            let healthURL = baseURL.appendingPathComponent("healthz")
            var req = URLRequest(url: healthURL)
            req.httpMethod = "GET"
            req.timeoutInterval = 2
            do {
                let (data, http) = try await transport(req)
                guard (200...299).contains(http.statusCode) else { continue }
                if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   json["telemetry"] as? Bool == true {
                    return baseURL
                }
            } catch {
                continue
            }
        }
        return nil
    }

    func uploadBatch(_ batch: [TranslationTelemetryEvent], to baseURL: URL) async throws {
        struct Payload: Encodable {
            let events: [TranslationTelemetryEvent]
        }

        let endpoint = baseURL
            .appendingPathComponent("api")
            .appendingPathComponent("translation-logs")
        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.setValue("application/json; charset=utf-8", forHTTPHeaderField: "Content-Type")
        req.httpBody = try encoder.encode(Payload(events: batch))
        req.timeoutInterval = 8

        let (_, http) = try await transport(req)
        guard (200...299).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
    }

    func loadSpoolIfNeeded() {
        guard !didLoadSpool else { return }
        didLoadSpool = true

        guard FileManager.default.fileExists(atPath: spoolFileURL.path),
              let content = try? String(contentsOf: spoolFileURL, encoding: .utf8) else {
            return
        }

        var loaded: [TranslationTelemetryEvent] = []
        for line in content.split(whereSeparator: \.isNewline) {
            guard let data = line.data(using: .utf8),
                  let event = try? decoder.decode(TranslationTelemetryEvent.self, from: data) else {
                continue
            }
            loaded.append(event)
        }
        if loaded.count > maxSpoolEventsLimit {
            loaded = Array(loaded.suffix(maxSpoolEventsLimit))
        }
        pendingEvents = loaded
    }

    func appendToSpoolFile(_ event: TranslationTelemetryEvent) {
        guard let data = try? encoder.encode(event) else { return }
        var lineData = data
        lineData.append(0x0A)

        let dir = spoolFileURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        if FileManager.default.fileExists(atPath: spoolFileURL.path),
           let handle = try? FileHandle(forWritingTo: spoolFileURL) {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: lineData)
        } else {
            try? lineData.write(to: spoolFileURL, options: .atomic)
        }
    }

    func persistSpool() {
        if pendingEvents.isEmpty {
            try? FileManager.default.removeItem(at: spoolFileURL)
            return
        }

        var buffer = Data()
        for event in pendingEvents {
            guard let line = try? encoder.encode(event) else { continue }
            buffer.append(line)
            buffer.append(0x0A)
        }
        let dir = spoolFileURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? buffer.write(to: spoolFileURL, options: .atomic)
    }

    static var currentAppVersion: String {
        let short = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev"
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "0"
        return "\(short) (\(build))"
    }
}
