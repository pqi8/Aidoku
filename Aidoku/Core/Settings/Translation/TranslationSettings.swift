//
//  TranslationSettings.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation

struct TranslationSettings: Sendable {
    var keys: [any SettingsDefault] {
        [
            enable,
            engine,
            localModel,
            skipEnglishChapters,
            overlayOpacity,
            fontScale,
            overlayPadding,
            showStatusIndicator
        ]
    }

    let enable = SettingsKey<Bool>("Translation.enable", default: false, requires: {
        if #unavailable(iOS 18.0) {
            return false
        }
        return nil
    })
    let engine = SettingsKey<TranslationEngineMode>("Translation.engine", default: .automatic)
    let localModel = SettingsKey<LocalLLMModel>("Translation.localModel", default: .exaone4_1_2B_Q4)
    let skipEnglishChapters = SettingsKey<Bool>("Translation.skipEnglishChapters", default: false)
    let overlayOpacity = SettingsKey<Double>("Translation.overlayOpacity", default: 0.96)
    let fontScale = SettingsKey<Double>("Translation.fontScale", default: 1)
    let overlayPadding = SettingsKey<Double>("Translation.overlayPadding", default: 4)
    let showStatusIndicator = SettingsKey<Bool>("Translation.showStatusIndicator", default: true)

    func isTranslationActive(forLanguage language: String?, sessionOverride: Bool?) -> Bool {
        guard #available(iOS 18.0, *) else { return false }
        let active = sessionOverride ?? enable.get()
        guard active else { return false }
        if sessionOverride == nil, skipEnglishChapters.get(), ComicSourceLanguage.isEnglishChapter(language) {
            return false
        }
        return true
    }
}
