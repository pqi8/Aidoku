//
//  LocalLLMModel.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation

enum LocalLLMModel: String, CaseIterable, SettingsValue, Sendable, Identifiable {
    case exaone4_1_2B_Q4 = "exaone-4.0-1.2b-q4"
    case exaone4_1_2B_Q8 = "exaone-4.0-1.2b-q8"
    case exaone35_2_4B_Q4 = "exaone-3.5-2.4b-q4"
    case hyMT2_1_8B_Q4 = "hy-mt2-1.8b-q4"

    enum ChatFormat: Sendable {
        case exaone4
        case exaone35
        case hyMT2
        case modelTemplate
    }

    var id: String { rawValue }

    var engineId: String { "local-gguf-\(rawValue)" }

    var displayName: String {
        switch self {
            case .exaone4_1_2B_Q4: "EXAONE 4.0 1.2B (Q4)"
            case .exaone4_1_2B_Q8: "EXAONE 4.0 1.2B (Q8)"
            case .exaone35_2_4B_Q4: "EXAONE 3.5 2.4B (Q4)"
            case .hyMT2_1_8B_Q4: "HY-MT2 1.8B (Q4)"
        }
    }

    var subtitle: String {
        switch self {
            case .exaone4_1_2B_Q4: "Korean, Spanish · ~812 MB · Fastest"
            case .exaone4_1_2B_Q8: "Korean, Spanish · ~1.36 GB · Higher precision"
            case .exaone35_2_4B_Q4: "Korean manhwa specialist · ~1.64 GB"
            case .hyMT2_1_8B_Q4: "KO, JA, ZH, ES · ~1.13 GB · Translation specialist"
        }
    }

    var filename: String {
        switch self {
            case .exaone4_1_2B_Q4: "EXAONE-4.0-1.2B-Q4_K_M.gguf"
            case .exaone4_1_2B_Q8: "EXAONE-4.0-1.2B-Q8_0.gguf"
            case .exaone35_2_4B_Q4: "EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf"
            case .hyMT2_1_8B_Q4: "Hy-MT2-1.8B-Q4_K_M.gguf"
        }
    }

    var downloadURL: URL {
        switch self {
            case .exaone4_1_2B_Q4:
                URL(string: "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/resolve/main/EXAONE-4.0-1.2B-Q4_K_M.gguf")!
            case .exaone4_1_2B_Q8:
                URL(string: "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/resolve/main/EXAONE-4.0-1.2B-Q8_0.gguf")!
            case .exaone35_2_4B_Q4:
                URL(string: "https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct-GGUF/resolve/main/EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf")!
            case .hyMT2_1_8B_Q4:
                URL(string: "https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf")!
        }
    }

    var approximateBytes: Int64 {
        switch self {
            case .exaone4_1_2B_Q4: 812_400_000
            case .exaone4_1_2B_Q8: 1_363_900_000
            case .exaone35_2_4B_Q4: 1_644_900_000
            case .hyMT2_1_8B_Q4: 1_133_100_000
        }
    }

    var chatFormat: ChatFormat {
        switch self {
            case .exaone4_1_2B_Q4, .exaone4_1_2B_Q8: .exaone4
            case .exaone35_2_4B_Q4: .exaone35
            case .hyMT2_1_8B_Q4: .hyMT2
        }
    }
}
