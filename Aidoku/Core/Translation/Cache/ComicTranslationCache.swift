//
//  ComicTranslationCache.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import CryptoKit
import Foundation

actor ComicTranslationCache {
    private final class SyncMemorySnapshot: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [String: PageTranslationResult] = [:]

        func get(_ key: String) -> PageTranslationResult? {
            lock.lock()
            let value = entries[key]
            lock.unlock()
            return value
        }

        func set(_ value: PageTranslationResult, forKey key: String) {
            lock.lock()
            entries[key] = value
            lock.unlock()
        }

        func remove(forKey key: String) {
            lock.lock()
            entries.removeValue(forKey: key)
            lock.unlock()
        }

        func removeAll() {
            lock.lock()
            entries.removeAll()
            lock.unlock()
        }
    }

    static let shared = ComicTranslationCache()

    private static let maxMemoryEntries = 240
    private static let hexDigits: [UInt8] = Array("0123456789abcdef".utf8)

    private let directoryURL: URL
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    private var didEnsureDirectory = false
    private var memoryCache: [String: PageTranslationResult] = [:]
    private var accessOrder: [String] = []
    private let syncSnapshot = SyncMemorySnapshot()

    init(directoryURL: URL? = nil) {
        if let directoryURL {
            self.directoryURL = directoryURL
        } else {
            let cachesURL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            self.directoryURL = cachesURL.appendingPathComponent("ComicTranslations", isDirectory: true)
        }
    }

    /// Generates a deterministic SHA-256 hex cache key for a translated comic page.
    static func makeCacheKey(
        pageIdentifier: String,
        engineId: String,
        sourceLanguage: String = "auto",
        targetLanguage: String = "en"
    ) -> String {
        let payload = "v6|\(sourceLanguage)|\(targetLanguage)|\(engineId)|\(pageIdentifier)"
        let digest = SHA256.hash(data: Data(payload.utf8))
        var hexBytes: [UInt8] = []
        hexBytes.reserveCapacity(64)
        for byte in digest {
            hexBytes.append(hexDigits[Int(byte >> 4)])
            hexBytes.append(hexDigits[Int(byte & 0x0F)])
        }
        return String(bytes: hexBytes, encoding: .utf8) ?? ""
    }

    /// Returns a cached translation result from the in-memory snapshot synchronously without awaiting the cache actor.
    nonisolated func cachedResultInMemory(forKey key: String) -> PageTranslationResult? {
        syncSnapshot.get(key)
    }

    /// Returns `true` if a non-empty cached entry exists in memory or on disk without reading or decoding disk payloads.
    func hasResult(forKey key: String) -> Bool {
        if memoryCache[key] != nil {
            return true
        }
        let url = fileURL(forKey: key)
        guard
            let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
            values.isRegularFile == true,
            (values.fileSize ?? 0) > 0
        else {
            return false
        }
        return true
    }

    /// Returns a cached translation result from memory or disk, updating LRU order on hit.
    func result(forKey key: String) -> PageTranslationResult? {
        if let cached = memoryCache[key] {
            touchAccessOrder(forKey: key)
            return cached
        }

        let url = fileURL(forKey: key)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }

        do {
            let data = try Data(contentsOf: url)
            let decoded = try decoder.decode(PageTranslationResult.self, from: data)
            insertIntoMemoryCache(decoded, forKey: key)
            return decoded
        } catch {
            LogManager.logger.error("Failed to read cached translation for \(key): \(error)")
            try? FileManager.default.removeItem(at: url)
            return nil
        }
    }

    /// Stores `result` in the in-memory LRU cache and persists it atomically to disk.
    func store(_ result: PageTranslationResult) {
        let key = result.cacheKey
        insertIntoMemoryCache(result, forKey: key)

        do {
            if !didEnsureDirectory || !FileManager.default.fileExists(atPath: directoryURL.path) {
                try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
                didEnsureDirectory = true
            }
            let data = try encoder.encode(result)
            try data.write(to: fileURL(forKey: key), options: .atomic)
        } catch {
            LogManager.logger.error("Failed to persist translation cache entry \(key): \(error)")
        }
    }

    /// Removes a single cached page from memory and disk.
    func remove(forKey key: String) {
        memoryCache.removeValue(forKey: key)
        syncSnapshot.remove(forKey: key)
        if let index = accessOrder.firstIndex(of: key) {
            accessOrder.remove(at: index)
        }

        let url = fileURL(forKey: key)
        if FileManager.default.fileExists(atPath: url.path) {
            do {
                try FileManager.default.removeItem(at: url)
            } catch {
                LogManager.logger.error("Failed to remove translation cache entry \(key): \(error)")
            }
        }
    }

    /// Clears all in-memory and on-disk cached translations and notifies observers on `@MainActor`.
    func clearAll() async {
        memoryCache.removeAll()
        accessOrder.removeAll()
        syncSnapshot.removeAll()
        didEnsureDirectory = false

        if FileManager.default.fileExists(atPath: directoryURL.path) {
            do {
                try FileManager.default.removeItem(at: directoryURL)
            } catch {
                LogManager.logger.error("Failed to clear translation cache: \(error)")
            }
        }

        await MainActor.run {
            NotificationCenter.default.post(name: Notification.Name("Translation.cacheCleared"), object: nil)
        }
    }

    /// Returns the number of cached pages on disk and their combined byte size.
    func stats() -> (pageCount: Int, totalBytes: Int) {
        guard FileManager.default.fileExists(atPath: directoryURL.path) else {
            return (0, 0)
        }

        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey]
        guard
            let urls = try? FileManager.default.contentsOfDirectory(
                at: directoryURL,
                includingPropertiesForKeys: keys,
                options: [.skipsHiddenFiles]
            )
        else {
            return (0, 0)
        }

        var pageCount = 0
        var totalBytes = 0

        for url in urls where url.pathExtension == "json" {
            guard
                let values = try? url.resourceValues(forKeys: Set(keys)),
                values.isRegularFile == true
            else {
                continue
            }
            pageCount += 1
            totalBytes += values.fileSize ?? 0
        }

        return (pageCount, totalBytes)
    }

    private func fileURL(forKey key: String) -> URL {
        let sanitized = key.map { character -> Character in
            if character.isASCII && (character.isLetter || character.isNumber || character == "-" || character == "_") {
                return character
            }
            return "_"
        }
        let filename = sanitized.isEmpty ? "entry" : String(sanitized)
        return directoryURL.appendingPathComponent("\(filename).json")
    }

    private func touchAccessOrder(forKey key: String) {
        if let index = accessOrder.firstIndex(of: key) {
            accessOrder.remove(at: index)
        }
        accessOrder.append(key)
    }

    private func insertIntoMemoryCache(_ result: PageTranslationResult, forKey key: String) {
        memoryCache[key] = result
        syncSnapshot.set(result, forKey: key)
        touchAccessOrder(forKey: key)

        while accessOrder.count > Self.maxMemoryEntries {
            let evictedKey = accessOrder.removeFirst()
            memoryCache.removeValue(forKey: evictedKey)
            syncSnapshot.remove(forKey: evictedKey)
        }
    }
}
