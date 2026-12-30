//
//  LocalLLMModel.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation

enum LocalLLMModel: String, CaseIterable, SettingsValue, Sendable, Identifiable {
    case gemma4_E4B_Aidoku_v7_1_Q5 = "gemma4-e4b-aidoku-v7.1-q5"
    case gemma4_E4B_Aidoku_v7_1_Q4 = "gemma4-e4b-aidoku-v7.1-q4"
    case gemma4_E4B_Aidoku_v6_2_Q4 = "gemma4-e4b-aidoku-v6.2-q4"
    case gemma4_E2B_Aidoku_v6_2_Q4 = "gemma4-e2b-aidoku-v6.2-q4"
    case gemma4_E4B_Aidoku_v5_IQ4 = "gemma4-e4b-aidoku-v5-iq4"
    case gemma4_E2B_Aidoku_v5_Q4 = "gemma4-e2b-aidoku-v5-q4"
    case qwen35_4B_Aidoku_v4_Q4 = "qwen35-4b-aidoku-v4-q4"
    case qwen35_4B_Aidoku_v3_Q4 = "qwen35-4b-aidoku-v3-q4"
    case qwen3_4B_Aidoku_v2_Q4 = "qwen3-4b-aidoku-v2-q4"
    case exaone4_1_2B_Q4 = "exaone-4.0-1.2b-q4"
    case exaone4_1_2B_Q8 = "exaone-4.0-1.2b-q8"
    case exaone35_2_4B_Q4 = "exaone-3.5-2.4b-q4"
    case hyMT2_1_8B_Q4 = "hy-mt2-1.8b-q4"

    enum ChatFormat: Sendable {
        case gemma4
        case qwen3
        case exaone4
        case exaone35
        case hyMT2
        case modelTemplate
    }

    static let defaultLocalModelServerURL = "http://192.168.50.77:11436"

    static func normalizedServerBaseURL(_ raw: String) -> String {
        var cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while cleaned.hasSuffix("/") {
            cleaned.removeLast()
        }
        guard !cleaned.isEmpty else {
            return defaultLocalModelServerURL
        }
        if !cleaned.contains("://") {
            cleaned = "http://\(cleaned)"
        }
        return cleaned
    }

    static func resolvedDownloadURL(for model: LocalLLMModel, serverBaseURL: String) -> URL {
        switch model {
            case .gemma4_E4B_Aidoku_v7_1_Q5, .gemma4_E4B_Aidoku_v7_1_Q4,
                 .gemma4_E4B_Aidoku_v6_2_Q4, .gemma4_E2B_Aidoku_v6_2_Q4,
                 .gemma4_E4B_Aidoku_v5_IQ4, .gemma4_E2B_Aidoku_v5_Q4,
                 .qwen35_4B_Aidoku_v4_Q4, .qwen35_4B_Aidoku_v3_Q4, .qwen3_4B_Aidoku_v2_Q4:
                let base = normalizedServerBaseURL(serverBaseURL)
                return URL(string: "\(base)/\(model.filename)")
                    ?? URL(string: "\(defaultLocalModelServerURL)/\(model.filename)")!
            case .exaone4_1_2B_Q4:
                return URL(string: "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/resolve/main/EXAONE-4.0-1.2B-Q4_K_M.gguf")!
            case .exaone4_1_2B_Q8:
                return URL(string: "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/resolve/main/EXAONE-4.0-1.2B-Q8_0.gguf")!
            case .exaone35_2_4B_Q4:
                return URL(string: "https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct-GGUF/resolve/main/EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf")!
            case .hyMT2_1_8B_Q4:
                return URL(string: "https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf")!
        }
    }

    var id: String { rawValue }

    var engineId: String { "local-gguf-\(rawValue)" }

    var displayName: String {
        switch self {
            case .gemma4_E4B_Aidoku_v7_1_Q5: "Gemma 4 E4B Aidoku v7.1 (Q5)"
            case .gemma4_E4B_Aidoku_v7_1_Q4: "Gemma 4 E4B Aidoku v7.1 (Q4)"
            case .gemma4_E4B_Aidoku_v6_2_Q4: "Gemma 4 E4B Aidoku v6.2 (Q4)"
            case .gemma4_E2B_Aidoku_v6_2_Q4: "Gemma 4 E2B Aidoku v6.2 (Q4)"
            case .gemma4_E4B_Aidoku_v5_IQ4: "Gemma 4 E4B Aidoku v5 (IQ4)"
            case .gemma4_E2B_Aidoku_v5_Q4: "Gemma 4 E2B Aidoku v5 (Q4)"
            case .qwen35_4B_Aidoku_v4_Q4: "Qwen3.5 4B Aidoku v4 (Q4)"
            case .qwen35_4B_Aidoku_v3_Q4: "Qwen3.5 4B Aidoku v3 (Q4)"
            case .qwen3_4B_Aidoku_v2_Q4: "Qwen3 4B Aidoku v2 (Q4)"
            case .exaone4_1_2B_Q4: "EXAONE 4.0 1.2B (Q4)"
            case .exaone4_1_2B_Q8: "EXAONE 4.0 1.2B (Q8)"
            case .exaone35_2_4B_Q4: "EXAONE 3.5 2.4B (Q4)"
            case .hyMT2_1_8B_Q4: "HY-MT2 1.8B (Q4)"
        }
    }

    var subtitle: String {
        switch self {
            case .gemma4_E4B_Aidoku_v7_1_Q5: "26B-distilled Gemma 4 E4B KO/ES manhwa (SFT+DPO+imatrix) · ~5.72 GB · Best quality"
            case .gemma4_E4B_Aidoku_v7_1_Q4: "26B-distilled Gemma 4 E4B KO/ES manhwa (SFT+DPO+imatrix) · ~5.30 GB · Lower RAM"
            case .gemma4_E4B_Aidoku_v6_2_Q4: "Fine-tuned Gemma 4 E4B KO/ES manhwa (SFT+DPO+imatrix) · ~5.30 GB · Previous v6.2"
            case .gemma4_E2B_Aidoku_v6_2_Q4: "Fine-tuned Gemma 4 E2B KO/ES manhwa (DPO+imatrix) · ~3.42 GB · Fast & compact"
            case .gemma4_E4B_Aidoku_v5_IQ4: "Fine-tuned Gemma 4 E4B KO/ES manhwa (SFT+DPO) · ~5.06 GB · Previous v5"
            case .gemma4_E2B_Aidoku_v5_Q4: "Fine-tuned Gemma 4 E2B KO/ES manhwa · ~3.42 GB · Previous v5"
            case .qwen35_4B_Aidoku_v4_Q4: "Fine-tuned Qwen3.5 KO/ES manhwa (SFT+DPO) · ~2.74 GB · Previous v4"
            case .qwen35_4B_Aidoku_v3_Q4: "Fine-tuned Qwen3.5 KO/ES manhwa · ~2.74 GB · Previous v3"
            case .qwen3_4B_Aidoku_v2_Q4: "Fine-tuned Qwen3 KO/ES manhwa · ~2.50 GB · Previous v2"
            case .exaone4_1_2B_Q4: "Korean, Spanish · ~812 MB · Fastest"
            case .exaone4_1_2B_Q8: "Korean, Spanish · ~1.36 GB · Higher precision"
            case .exaone35_2_4B_Q4: "Korean manhwa specialist · ~1.64 GB"
            case .hyMT2_1_8B_Q4: "KO, JA, ZH, ES · ~1.13 GB · Translation specialist"
        }
    }

    var filename: String {
        switch self {
            case .gemma4_E4B_Aidoku_v7_1_Q5: "Gemma4-E4B-Aidoku-v7.1-Q5_K_M.gguf"
            case .gemma4_E4B_Aidoku_v7_1_Q4: "Gemma4-E4B-Aidoku-v7.1-Q4_K_M.gguf"
            case .gemma4_E4B_Aidoku_v6_2_Q4: "Gemma4-E4B-Aidoku-v6.2-Q4_K_M.gguf"
            case .gemma4_E2B_Aidoku_v6_2_Q4: "Gemma4-E2B-Aidoku-v6.2-Q4_K_M.gguf"
            case .gemma4_E4B_Aidoku_v5_IQ4: "Gemma4-E4B-Aidoku-v5-IQ4_XS.gguf"
            case .gemma4_E2B_Aidoku_v5_Q4: "Gemma4-E2B-Aidoku-v5-Q4_K_M.gguf"
            case .qwen35_4B_Aidoku_v4_Q4: "Qwen3.5-4B-Aidoku-v4-Q4_K_M.gguf"
            case .qwen35_4B_Aidoku_v3_Q4: "Qwen3.5-4B-Aidoku-v3-Q4_K_M.gguf"
            case .qwen3_4B_Aidoku_v2_Q4: "Qwen3-4B-Aidoku-v2-Q4_K_M.gguf"
            case .exaone4_1_2B_Q4: "EXAONE-4.0-1.2B-Q4_K_M.gguf"
            case .exaone4_1_2B_Q8: "EXAONE-4.0-1.2B-Q8_0.gguf"
            case .exaone35_2_4B_Q4: "EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf"
            case .hyMT2_1_8B_Q4: "Hy-MT2-1.8B-Q4_K_M.gguf"
        }
    }

    var downloadURL: URL {
        Self.resolvedDownloadURL(for: self, serverBaseURL: AppSettings.translation.localModelServerURL.get())
    }

    var approximateBytes: Int64 {
        switch self {
            case .gemma4_E4B_Aidoku_v7_1_Q5: 5_723_992_992
            case .gemma4_E4B_Aidoku_v7_1_Q4: 5_302_268_832
            case .gemma4_E4B_Aidoku_v6_2_Q4: 5_302_268_832
            case .gemma4_E2B_Aidoku_v6_2_Q4: 3_416_114_496
            case .gemma4_E4B_Aidoku_v5_IQ4: 5_057_873_504
            case .gemma4_E2B_Aidoku_v5_Q4: 3_416_124_992
            case .qwen35_4B_Aidoku_v4_Q4: 2_741_241_664
            case .qwen35_4B_Aidoku_v3_Q4: 2_741_241_664
            case .qwen3_4B_Aidoku_v2_Q4: 2_497_280_448
            case .exaone4_1_2B_Q4: 812_400_000
            case .exaone4_1_2B_Q8: 1_363_900_000
            case .exaone35_2_4B_Q4: 1_644_900_000
            case .hyMT2_1_8B_Q4: 1_133_100_000
        }
    }

    var chatFormat: ChatFormat {
        switch self {
            case .gemma4_E4B_Aidoku_v7_1_Q5, .gemma4_E4B_Aidoku_v7_1_Q4,
                 .gemma4_E4B_Aidoku_v6_2_Q4, .gemma4_E2B_Aidoku_v6_2_Q4,
                 .gemma4_E4B_Aidoku_v5_IQ4, .gemma4_E2B_Aidoku_v5_Q4: .gemma4
            case .qwen35_4B_Aidoku_v4_Q4, .qwen35_4B_Aidoku_v3_Q4, .qwen3_4B_Aidoku_v2_Q4: .qwen3
            case .exaone4_1_2B_Q4, .exaone4_1_2B_Q8: .exaone4
            case .exaone35_2_4B_Q4: .exaone35
            case .hyMT2_1_8B_Q4: .hyMT2
        }
    }

    var usesRichV6Prompts: Bool {
        switch self {
            case .gemma4_E4B_Aidoku_v7_1_Q5, .gemma4_E4B_Aidoku_v7_1_Q4: true
            default: false
        }
    }

    /// Pass-2 multi-page scene localization polish requires a model trained on editor prompts.
    var supportsScenePolish: Bool {
        false
    }
}
