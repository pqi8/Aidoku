//
//  ComicTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation
#if canImport(Translation)
import Translation
#endif
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Protocol implemented by local on-device comic translation engines.
@available(iOS 18.0, *)
protocol ComicTranslationEngine: Sendable {
    var id: String { get }
    var displayName: String { get }

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String]
}

/// Availability probes for Apple Translation language packs and Apple Intelligence models.
struct ComicTranslationCapabilities: Sendable {
    enum PackStatus: Equatable, Sendable {
        case installed
        case downloadable
        case unsupported
        case unavailableOS
    }

    enum LLMAvailability: Equatable, Sendable {
        case available
        case notEnabled
        case modelNotReady
        case deviceNotEligible
        case unavailableOS
    }

    @available(iOS 16.0, *)
    static func packStatus(
        for source: ComicSourceLanguage,
        to target: Locale.Language = Locale.Language(identifier: "en")
    ) async -> PackStatus {
        #if canImport(Translation)
        if #available(iOS 18.0, *) {
            let availability = LanguageAvailability()
            let status = await availability.status(
                from: source.localeLanguage,
                to: target
            )
            switch status {
                case .installed:
                    return .installed
                case .supported:
                    return .downloadable
                case .unsupported:
                    return .unsupported
                @unknown default:
                    return .unsupported
            }
        }
        #endif
        return .unavailableOS
    }

    static func koreanEnglishPackStatus() async -> PackStatus {
        if #available(iOS 16.0, *) {
            return await packStatus(for: .korean)
        }
        return .unavailableOS
    }

    static func allPackStatuses() async -> [ComicSourceLanguage: PackStatus] {
        var statuses: [ComicSourceLanguage: PackStatus] = [:]
        for language in ComicSourceLanguage.allCases {
            if #available(iOS 16.0, *) {
                statuses[language] = await packStatus(for: language)
            } else {
                statuses[language] = .unavailableOS
            }
        }
        return statuses
    }

    static func appleIntelligenceStatus() -> LLMAvailability {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            switch SystemLanguageModel.default.availability {
                case .available:
                    return .available
                case let .unavailable(reason):
                    switch reason {
                        case .appleIntelligenceNotEnabled:
                            return .notEnabled
                        case .modelNotReady:
                            return .modelNotReady
                        case .deviceNotEligible:
                            return .deviceNotEligible
                        @unknown default:
                            return .deviceNotEligible
                    }
            }
        }
        #endif
        return .unavailableOS
    }
}
