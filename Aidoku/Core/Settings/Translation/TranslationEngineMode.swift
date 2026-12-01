//
//  TranslationEngineMode.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation

enum TranslationEngineMode: String, CaseIterable, SettingsValue, Sendable {
    case automatic
    case appleIntelligence
    case appleTranslation
    case localLLM

    var title: String {
        switch self {
            case .automatic: NSLocalizedString("TRANSLATION_ENGINE_AUTOMATIC")
            case .appleIntelligence: NSLocalizedString("TRANSLATION_ENGINE_APPLE_INTELLIGENCE")
            case .appleTranslation: NSLocalizedString("TRANSLATION_ENGINE_APPLE_TRANSLATE")
            case .localLLM: NSLocalizedString("TRANSLATION_ENGINE_LOCAL_LLM")
        }
    }
}
