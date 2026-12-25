//
//  ComicSeriesGlossary.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/15/26.
//

import CryptoKit
import Foundation

/// Lightweight, persistent per-series glossary (Series Bible) that deterministically tracks recurring
/// character names and honorifics across pages and chapters with zero extra LLM latency.
@available(iOS 18.0, *)
actor ComicSeriesGlossary {
    static let shared = ComicSeriesGlossary()

    private struct StoredGlossary: Codable {
        var termCounts: [String: Int]
        var updatedAt: Date
    }

    private static let maxSeriesInMemory = 32
    private static let maxTermsPerSeries = 10

    private static let honorificTerms: Set<String> = [
        "Oppa", "Noona", "Hyung", "Unnie", "Sunbae", "Hoobae", "Ahjussi", "Ahjumma",
        "Team Leader", "Department Head", "Section Chief", "My Lady", "Your Grace", "Your Highness"
    ]

    private static let commonCapitalizedWords: Set<String> = [
        "I", "I'm", "I've", "I'll", "I'd", "You", "You're", "He", "He's", "She", "She's",
        "We", "We're", "They", "They're", "It", "It's", "The", "This", "That", "These", "Those",
        "What", "Why", "Who", "Where", "When", "How", "Yes", "No", "Yeah", "Nope", "Wait",
        "Stop", "Hey", "Well", "Oh", "Ah", "Uh", "Huh", "Haa", "Ugh", "Hmm", "Okay", "Ok",
        "Right", "Sure", "Fine", "Good", "Great", "Nice", "Sorry", "Please", "Thanks", "Thank",
        "Look", "Listen", "Come", "Go", "Let", "Let's", "Don't", "Do", "Did", "Does", "Can",
        "Can't", "Could", "Would", "Should", "Will", "Won't", "Just", "Now", "Then", "Here",
        "There", "And", "But", "Or", "So", "If", "Because", "Maybe", "Actually", "Really",
        "Even", "Still", "Already", "Never", "Always", "All", "Some", "Not", "My", "Your",
        "His", "Her", "Our", "Their", "Me", "Him", "Us", "Them", "Damn", "Fuck", "Shit",
        "God", "Jesus", "Hell", "Mom", "Dad", "Mother", "Father", "Brother", "Sister", "Sir",
        "Ma'am", "Miss", "Mr", "Mrs", "Ms", "Dr", "Boss", "Chief", "Director", "President",
        "Professor", "Teacher", "Doctor", "Manager", "Captain", "Master", "Lord", "Lady",
        "Are", "Is", "Am", "Was", "Were", "Have", "Has", "Had", "Be", "Been", "Being",
        "Hold", "Give", "Take", "Get", "Got", "Make", "Made", "Know", "Think", "See",
        "Say", "Said", "Tell", "Told", "Want", "Need", "Feel", "Like", "Love", "Hate", "Leave",
        "Stay", "Keep", "Put", "Try", "Use", "Work", "Play", "Run", "Walk", "Sit", "Stand",
        "One", "Two", "Three", "First", "Last", "Next", "Only", "More", "Most", "Very", "Too",
        "Much", "Many", "Nothing", "Something", "Everything", "Anything", "Someone", "Anyone",
        "Everyone", "Nobody", "Somebody", "Anybody", "Everybody", "Today", "Tomorrow", "Yesterday",
        "Morning", "Night", "Anyway", "Seriously", "Honestly", "Whoa", "Wow", "Gasp", "Sigh",
        "Hmph", "Tsk", "Agh", "Ack", "Argh", "Ouch", "Phew", "Whew", "Yikes", "Oops",
        "Of", "In", "On", "At", "To", "For", "From", "With", "By", "About", "Into", "Out",
        "Up", "Down", "Off", "Over", "Under", "Again", "Back", "Away", "After", "Before",
        "Since", "While", "Until", "Though", "Although", "Unless", "Whether", "Either",
        "Neither", "Both", "Such", "Little", "Few", "Enough", "Quite", "Rather", "Pretty",
        "Almost", "Excuse", "Pardon", "Welcome", "Hello", "Hi", "Bye", "Goodbye", "Later"
    ]

    private static let properNounRegex = try? NSRegularExpression(
        pattern: #"(?<![.!?…]\s)(?<!^)\b([A-Z][a-z]{2,}(?:[- ][A-Z][a-z]{2,})?)\b"#
    )
    private static let honorificRegex: NSRegularExpression? = {
        let pattern = honorificTerms
            .sorted { $0.count != $1.count ? $0.count > $1.count : $0 < $1 }
            .map { NSRegularExpression.escapedPattern(for: $0) }
            .joined(separator: "|")
        return try? NSRegularExpression(pattern: #"\b(?:\#(pattern))\b"#)
    }()
    private static let hexDigits: [UInt8] = Array("0123456789abcdef".utf8)

    private let directoryURL: URL
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    private var didEnsureDirectory = false
    private var memoryStore: [String: StoredGlossary] = [:]
    private var accessOrder: [String] = []

    init(directoryURL: URL? = nil) {
        if let directoryURL {
            self.directoryURL = directoryURL
        } else {
            let appSupport = FileManager.default.applicationSupportDirectory
            self.directoryURL = appSupport.appendingPathComponent("ComicSeriesGlossary", isDirectory: true)
        }
    }

    /// Returns the top recurring proper nouns and honorifics for `seriesKey`.
    func terms(forSeriesKey seriesKey: String?) -> [String] {
        guard let key = normalizedKey(seriesKey) else { return [] }
        let entry = loadEntry(forKey: key)
        return Self.rankTerms(from: entry.termCounts)
    }

    /// Extracts proper nouns and honorifics from translated dialogue lines and updates the persistent glossary.
    func recordTranslatedLines(_ lines: [String], forSeriesKey seriesKey: String?) {
        guard let key = normalizedKey(seriesKey), !lines.isEmpty else { return }
        let extracted = Self.extractCandidateCounts(from: lines)
        guard !extracted.isEmpty else { return }

        var entry = loadEntry(forKey: key)
        for (term, count) in extracted {
            entry.termCounts[term, default: 0] += count
        }
        // Keep bounded to top 48 tracked terms so files stay tiny.
        if entry.termCounts.count > 48 {
            let top = entry.termCounts.sorted { lhs, rhs in
                lhs.value != rhs.value ? lhs.value > rhs.value : lhs.key < rhs.key
            }.prefix(48)
            entry.termCounts = Dictionary(uniqueKeysWithValues: top.map { ($0.key, $0.value) })
        }
        entry.updatedAt = Date()
        saveEntry(entry, forKey: key)
    }

    /// Deterministically extracts candidate proper nouns and comic honorifics from English dialogue lines.
    nonisolated static func extractCandidateCounts(from lines: [String]) -> [String: Int] {
        var counts: [String: Int] = [:]
        for line in lines {
            let nsLine = line as NSString
            let fullRange = NSRange(location: 0, length: nsLine.length)
            if let honorificRegex {
                var matchedInLine: Set<String> = []
                for match in honorificRegex.matches(in: line, range: fullRange) where match.range.location != NSNotFound {
                    let matched = nsLine.substring(with: match.range)
                    if matchedInLine.insert(matched).inserted {
                        counts[matched, default: 0] += 1
                    }
                }
            }
            guard let properNounRegex else { continue }
            let matches = properNounRegex.matches(in: line, range: fullRange)
            for match in matches {
                let range = match.range(at: 1)
                guard range.location != NSNotFound else { continue }
                let candidate = nsLine.substring(with: range).trimmingCharacters(in: .whitespacesAndNewlines)
                let parts = candidate.split(separator: " ").map(String.init)
                guard !parts.isEmpty else { continue }
                if parts.allSatisfy({ commonCapitalizedWords.contains($0) }) {
                    continue
                }
                if parts.count == 1, commonCapitalizedWords.contains(parts[0]) {
                    continue
                }
                counts[candidate, default: 0] += 1
            }
        }
        return counts
    }

    nonisolated static func rankTerms(from counts: [String: Int]) -> [String] {
        let sorted = counts.sorted { lhs, rhs in
            lhs.value != rhs.value ? lhs.value > rhs.value : lhs.key < rhs.key
        }
        var result: [String] = []
        result.reserveCapacity(maxTermsPerSeries)
        for (term, count) in sorted {
            let isTwoWordName = term.contains(" ") && term.count >= 6
            if count >= 2 || honorificTerms.contains(term) || isTwoWordName {
                result.append(term)
                if result.count >= maxTermsPerSeries {
                    break
                }
            }
        }
        return result
    }

    private func normalizedKey(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }

    private func loadEntry(forKey key: String) -> StoredGlossary {
        if let cached = memoryStore[key] {
            touchKey(key)
            return cached
        }
        let url = fileURL(forKey: key)
        if let data = try? Data(contentsOf: url),
           let decoded = try? decoder.decode(StoredGlossary.self, from: data)
        {
            insertMemory(decoded, forKey: key)
            return decoded
        }
        let legacyURL = legacyFileURL(forKey: key)
        if legacyURL != url,
           let data = try? Data(contentsOf: legacyURL),
           let decoded = try? decoder.decode(StoredGlossary.self, from: data)
        {
            insertMemory(decoded, forKey: key)
            return decoded
        }
        let empty = StoredGlossary(termCounts: [:], updatedAt: Date())
        insertMemory(empty, forKey: key)
        return empty
    }

    private func saveEntry(_ entry: StoredGlossary, forKey key: String) {
        insertMemory(entry, forKey: key)
        do {
            if !didEnsureDirectory || !FileManager.default.fileExists(atPath: directoryURL.path) {
                try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
                didEnsureDirectory = true
            }
            let data = try encoder.encode(entry)
            try data.write(to: fileURL(forKey: key), options: .atomic)
        } catch {
            // Non-fatal: in-memory glossary remains available for the active session.
        }
    }

    private func insertMemory(_ entry: StoredGlossary, forKey key: String) {
        memoryStore[key] = entry
        touchKey(key)
        while accessOrder.count > Self.maxSeriesInMemory, !accessOrder.isEmpty {
            let evicted = accessOrder.removeFirst()
            memoryStore.removeValue(forKey: evicted)
        }
    }

    private func touchKey(_ key: String) {
        accessOrder.removeAll { $0 == key }
        accessOrder.append(key)
    }

    nonisolated static func storageFilename(forKey key: String) -> String {
        let safe = key.unicodeScalars.map { scalar -> String in
            CharacterSet.alphanumerics.contains(scalar) ? String(scalar) : "_"
        }.joined()
        let prefix = String(safe.prefix(48))
        let digest = SHA256.hash(data: Data(key.utf8))
        var hashBytes: [UInt8] = []
        hashBytes.reserveCapacity(16)
        for byte in digest.prefix(8) {
            hashBytes.append(hexDigits[Int(byte >> 4)])
            hashBytes.append(hexDigits[Int(byte & 0x0F)])
        }
        let hashSuffix = String(bytes: hashBytes, encoding: .utf8) ?? ""
        let stem = prefix.isEmpty ? "series" : prefix
        return "\(stem)-\(hashSuffix).json"
    }

    nonisolated static func legacyStorageFilename(forKey key: String) -> String {
        let safe = key.unicodeScalars.map { scalar -> String in
            CharacterSet.alphanumerics.contains(scalar) ? String(scalar) : "_"
        }.joined()
        let truncated = String(safe.prefix(80))
        return "\(truncated).json"
    }

    private func fileURL(forKey key: String) -> URL {
        directoryURL.appendingPathComponent(Self.storageFilename(forKey: key), isDirectory: false)
    }

    private func legacyFileURL(forKey key: String) -> URL {
        directoryURL.appendingPathComponent(Self.legacyStorageFilename(forKey: key), isDirectory: false)
    }
}
