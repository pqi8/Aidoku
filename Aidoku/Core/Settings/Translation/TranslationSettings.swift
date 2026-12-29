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
            localModelServerURL,
            remoteURL,
            remoteTailscaleURL,
            remoteModel,
            remoteAPIKey,
            skipEnglishChapters,
            pretranslateChapter,
            overlayOpacity,
            fontScale,
            overlayPadding,
            showStatusIndicator,
            telemetryEnabled,
            telemetryTailscaleURL
        ]
    }

    let enable = SettingsKey<Bool>("Translation.enable", default: false, requires: {
        if #unavailable(iOS 18.0) {
            return false
        }
        return nil
    })
    let engine = SettingsKey<TranslationEngineMode>("Translation.engine", default: .automatic)
    let localModel = SettingsKey<LocalLLMModel>("Translation.localModel", default: .gemma4_E4B_Aidoku_v6_2_Q4)
    let localModelServerURL = SettingsKey<String>("Translation.localModelServerURL", default: "http://192.168.50.77:11436")
    let remoteURL = SettingsKey<String>("Translation.remoteURL", default: "http://192.168.50.77:11434")
    let remoteTailscaleURL = SettingsKey<String>("Translation.remoteTailscaleURL", default: "")
    let remoteModel = SettingsKey<String>("Translation.remoteModel", default: "gemma4:26b")
    let remoteAPIKey = SettingsKey<String>("Translation.remoteAPIKey", default: "")
    let skipEnglishChapters = SettingsKey<Bool>("Translation.skipEnglishChapters", default: false)
    let pretranslateChapter = SettingsKey<Bool>("Translation.pretranslateChapter", default: true)
    let overlayOpacity = SettingsKey<Double>("Translation.overlayOpacity", default: 0.96)
    let fontScale = SettingsKey<Double>("Translation.fontScale", default: 1)
    let overlayPadding = SettingsKey<Double>("Translation.overlayPadding", default: 4)
    let showStatusIndicator = SettingsKey<Bool>("Translation.showStatusIndicator", default: true)
    let telemetryEnabled = SettingsKey<Bool>("Translation.telemetryEnabled", default: true)
    let telemetryTailscaleURL = SettingsKey<String>("Translation.telemetryTailscaleURL", default: "")

    var activeEngineSignature: String {
        let currentEngine = engine.get()
        switch currentEngine {
            case .localLLM:
                return "localLLM|\(localModel.get().rawValue)"
            case .remoteLLM:
                let url = remoteURL.get().trimmingCharacters(in: .whitespacesAndNewlines)
                let tsURL = remoteTailscaleURL.get().trimmingCharacters(in: .whitespacesAndNewlines)
                let model = remoteModel.get().trimmingCharacters(in: .whitespacesAndNewlines)
                return "remoteLLM|\(url)|\(tsURL)|\(model)"
            case .automatic, .appleIntelligence, .appleTranslation:
                return currentEngine.rawValue
        }
    }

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
