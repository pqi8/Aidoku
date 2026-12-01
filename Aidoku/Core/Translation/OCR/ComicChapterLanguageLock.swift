//
//  ComicChapterLanguageLock.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/01/26.
//

import Foundation

/// Caches per-chapter comic source language locks and manual overrides across pages.
actor ComicChapterLanguageLock {
    struct Entry: Sendable {
        var autoLockedLanguage: ComicSourceLanguage?
        var userOverride: ComicSourceLanguage?
        var evidenceBubbles: Int
        var maxBubbleLetters: Int
    }

    static let shared = ComicChapterLanguageLock()

    private let maxEntries: Int
    private var entries: [String: Entry] = [:]
    private var accessOrder: [String] = []

    init(maxEntries: Int = 24) {
        self.maxEntries = max(0, maxEntries)
    }

    /// Resolves the effective language hint using user override, valid explicit metadata, and chapter auto-lock in priority order.
    func effectiveLanguageHint(
        for chapterKey: String?,
        explicitChapterLanguage: String?
    ) -> String? {
        let key = normalizedKey(chapterKey)
        if let key, let override = entries[key]?.userOverride {
            touchKey(key)
            return override.rawValue
        }

        if ComicSourceLanguage.from(chapterLanguage: explicitChapterLanguage) != nil {
            return explicitChapterLanguage
        }

        if let key, let locked = entries[key]?.autoLockedLanguage {
            touchKey(key)
            return locked.rawValue
        }

        return explicitChapterLanguage
    }

    /// Records a page's OCR detection for `chapterKey`, locking once confident dialogue evidence is observed.
    func recordDetection(
        chapterKey: String?,
        detectedLanguage: ComicSourceLanguage?,
        bubbles: [OCRTextBubble]
    ) {
        guard let key = normalizedKey(chapterKey), let detectedLanguage else { return }
        if let existing = entries[key], existing.userOverride != nil {
            touchKey(key)
            return
        }

        let matchingBubbles = bubbles.filter { $0.sourceLanguage == detectedLanguage }
        let maxLetters = matchingBubbles.reduce(0) { best, bubble in
            let letterCount = bubble.text.unicodeScalars.reduce(0) { count, scalar in
                count + (CharacterSet.letters.contains(scalar) ? 1 : 0)
            }
            return max(best, letterCount)
        }

        guard matchingBubbles.count >= 2 || maxLetters >= 12 else { return }

        if var existing = entries[key], let currentLocked = existing.autoLockedLanguage {
            if currentLocked == detectedLanguage {
                existing.evidenceBubbles += matchingBubbles.count
                existing.maxBubbleLetters = max(existing.maxBubbleLetters, maxLetters)
                entries[key] = existing
                touchKey(key)
            } else if
                existing.evidenceBubbles <= 2
                && matchingBubbles.count > existing.evidenceBubbles
                && matchingBubbles.count >= 3
            {
                existing.autoLockedLanguage = detectedLanguage
                existing.evidenceBubbles = matchingBubbles.count
                existing.maxBubbleLetters = maxLetters
                entries[key] = existing
                touchKey(key)
            }
        } else {
            entries[key] = Entry(
                autoLockedLanguage: detectedLanguage,
                userOverride: nil,
                evidenceBubbles: matchingBubbles.count,
                maxBubbleLetters: maxLetters
            )
            touchKey(key)
            evictIfNeeded()
        }
    }

    /// Sets or clears a manual source-language override for `chapterKey`.
    func setUserOverride(_ language: ComicSourceLanguage?, for chapterKey: String?) {
        guard let key = normalizedKey(chapterKey) else { return }

        if let language {
            if var existing = entries[key] {
                existing.userOverride = language
                entries[key] = existing
            } else {
                entries[key] = Entry(
                    autoLockedLanguage: nil,
                    userOverride: language,
                    evidenceBubbles: 0,
                    maxBubbleLetters: 0
                )
            }
            touchKey(key)
            evictIfNeeded()
        } else if var existing = entries[key] {
            existing.userOverride = nil
            if existing.autoLockedLanguage != nil {
                entries[key] = existing
                touchKey(key)
            } else {
                entries.removeValue(forKey: key)
                accessOrder.removeAll { $0 == key }
            }
        }
    }

    /// Returns the active manual override or auto-locked language for `chapterKey`.
    func lockedLanguage(for chapterKey: String?) -> ComicSourceLanguage? {
        guard let key = normalizedKey(chapterKey), let entry = entries[key] else { return nil }
        touchKey(key)
        return entry.userOverride ?? entry.autoLockedLanguage
    }

    /// Returns `true` when `chapterKey` currently has an explicit user language override.
    func hasOverride(for chapterKey: String?) -> Bool {
        guard let key = normalizedKey(chapterKey), let entry = entries[key] else { return false }
        return entry.userOverride != nil
    }

    /// Returns the explicit user source-language override for `chapterKey`, if any.
    func userOverride(for chapterKey: String?) -> ComicSourceLanguage? {
        guard let key = normalizedKey(chapterKey), let entry = entries[key] else { return nil }
        touchKey(key)
        return entry.userOverride
    }

    /// Clears all lock and override state for `chapterKey`.
    func clear(chapterKey: String?) {
        guard let key = normalizedKey(chapterKey) else { return }
        entries.removeValue(forKey: key)
        accessOrder.removeAll { $0 == key }
    }

    /// Clears all cached chapter language locks and overrides.
    func clearAll() {
        entries.removeAll()
        accessOrder.removeAll()
    }

    private func normalizedKey(_ chapterKey: String?) -> String? {
        guard
            let trimmed = chapterKey?.trimmingCharacters(in: .whitespacesAndNewlines),
            !trimmed.isEmpty
        else {
            return nil
        }
        return trimmed
    }

    private func touchKey(_ key: String) {
        accessOrder.removeAll { $0 == key }
        accessOrder.append(key)
    }

    private func evictIfNeeded() {
        while accessOrder.count > maxEntries && !accessOrder.isEmpty {
            let oldestKey = accessOrder.removeFirst()
            entries.removeValue(forKey: oldestKey)
        }
    }
}
