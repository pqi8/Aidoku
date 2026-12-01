//
//  HangulTextFilter.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

enum HangulTextFilter {
    /// Returns `true` if `text` contains any Hangul syllable, Jamo, or Compatibility Jamo scalar.
    static func containsHangul(_ text: String) -> Bool {
        text.unicodeScalars.contains {
            (0xAC00...0xD7A3).contains($0.value)
                || (0x1100...0x11FF).contains($0.value)
                || (0x3130...0x318F).contains($0.value)
        }
    }

    /// Trims leading/trailing whitespace and newlines, collapsing internal whitespace runs to single spaces.
    static func normalizedKoreanText(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    /// Returns `true` when `text` contains Hangul characters and remains non-empty after normalization.
    static func shouldTranslateBubble(_ text: String) -> Bool {
        containsHangul(text) && !normalizedKoreanText(text).isEmpty
    }
}
