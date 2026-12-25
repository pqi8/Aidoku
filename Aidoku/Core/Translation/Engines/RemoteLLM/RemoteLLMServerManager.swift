//
//  RemoteLLMServerManager.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/01/26.
//

import Combine
import Foundation

/// Metadata describing an available model hosted on a remote Ollama or OpenAI-compatible server.
struct RemoteLLMModelInfo: Equatable, Hashable, Sendable, Identifiable {
    let name: String
    let sizeBytes: Int64?
    let parameterSize: String?

    var id: String { name }

    var subtitle: String? {
        var parts: [String] = []
        if let parameterSize, !parameterSize.isEmpty {
            parts.append(parameterSize)
        }
        if let sizeBytes, sizeBytes > 0 {
            parts.append(ByteCountFormatter.string(fromByteCount: sizeBytes, countStyle: .file))
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}

/// Wire protocol supported by the configured remote inference endpoint.
enum RemoteLLMAPIStyle: Equatable, Sendable {
    case ollama
    case openAICompatible
}

/// HTTP client helpers for Ollama (`/api/chat`, `/api/tags`) and OpenAI-compatible (`/v1/...`) endpoints.
enum RemoteLLMClient {
    static func normalizedBaseURL(_ raw: String) -> String {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        guard !trimmed.isEmpty else { return "" }
        let lowered = trimmed.lowercased()
        if !lowered.hasPrefix("http://") && !lowered.hasPrefix("https://") {
            trimmed = "http://\(trimmed)"
        }
        return trimmed
    }

    static func apiStyle(for baseURL: String) -> RemoteLLMAPIStyle {
        let lowered = normalizedBaseURL(baseURL).lowercased()
        if lowered.hasSuffix("/v1") || lowered.hasSuffix("/v1/chat/completions") {
            return .openAICompatible
        }
        return .ollama
    }

    static func endpointLabel(for baseURL: String) -> String {
        let normalized = normalizedBaseURL(baseURL)
        guard let url = URL(string: normalized), let host = url.host, !host.isEmpty else {
            return normalized.isEmpty ? baseURL : normalized
        }
        if let port = url.port {
            return "\(host):\(port)"
        }
        return host
    }

    static func buildChatRequest(
        baseURL: String,
        model: String,
        apiKey: String = "",
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int = 768,
        temperature: Double = 0.1,
        timeout: TimeInterval = 60
    ) throws -> URLRequest {
        let trimmedModel = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedModel.isEmpty else {
            throw ComicTranslationError.translationFailed("Enter a remote model name first.")
        }

        let normalized = normalizedBaseURL(baseURL)
        let style = apiStyle(for: normalized)
        let endpointString: String
        switch style {
            case .ollama:
                endpointString = "\(normalized)/api/chat"
            case .openAICompatible:
                if normalized.lowercased().hasSuffix("/chat/completions") {
                    endpointString = normalized
                } else {
                    endpointString = "\(normalized)/chat/completions"
                }
        }

        guard let url = URL(string: endpointString), let host = url.host, !host.isEmpty else {
            throw ComicTranslationError.translationFailed("Invalid remote server URL: \(baseURL)")
        }

        var messages: [[String: String]] = []
        if !systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            messages.append(["role": "system", "content": systemPrompt])
        }
        messages.append(["role": "user", "content": userPrompt])

        let bodyObject: [String: Any]
        switch style {
            case .ollama:
                bodyObject = [
                    "model": trimmedModel,
                    "stream": false,
                    "think": false,
                    "keep_alive": "15m",
                    "options": [
                        "temperature": temperature,
                        "num_predict": maxTokens
                    ],
                    "messages": messages
                ]
            case .openAICompatible:
                bodyObject = [
                    "model": trimmedModel,
                    "stream": false,
                    "temperature": temperature,
                    "max_tokens": maxTokens,
                    "messages": messages
                ]
        }

        var request = URLRequest(url: url, timeoutInterval: timeout)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedKey.isEmpty {
            request.setValue("Bearer \(trimmedKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: bodyObject)
        return request
    }

    static func extractChatContent(from data: Data, style: RemoteLLMAPIStyle) throws -> String {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ComicTranslationError.translationFailed("Remote server returned invalid JSON.")
        }

        if let errorMessage = parseErrorMessage(from: json) {
            throw ComicTranslationError.translationFailed(errorMessage)
        }

        if style == .ollama, let content = ollamaContent(from: json) {
            return content
        }
        if let content = openAIContent(from: json) {
            return content
        }
        if style != .ollama, let content = ollamaContent(from: json) {
            return content
        }

        throw ComicTranslationError.translationFailed("Remote server returned an empty response.")
    }

    static func parseModelsResponse(from data: Data) -> [RemoteLLMModelInfo] {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return []
        }

        var rawModels: [RemoteLLMModelInfo] = []
        if let ollamaModels = json["models"] as? [[String: Any]] {
            for entry in ollamaModels {
                let rawName = (entry["name"] as? String) ?? (entry["model"] as? String) ?? ""
                let sizeBytes = (entry["size"] as? NSNumber)?.int64Value
                let details = entry["details"] as? [String: Any]
                let parameterSize = details?["parameter_size"] as? String
                rawModels.append(
                    RemoteLLMModelInfo(
                        name: rawName.trimmingCharacters(in: .whitespacesAndNewlines),
                        sizeBytes: sizeBytes,
                        parameterSize: parameterSize?.trimmingCharacters(in: .whitespacesAndNewlines)
                    )
                )
            }
        } else if let openAIModels = json["data"] as? [[String: Any]] {
            for entry in openAIModels {
                let rawName = (entry["id"] as? String) ?? ""
                rawModels.append(
                    RemoteLLMModelInfo(
                        name: rawName.trimmingCharacters(in: .whitespacesAndNewlines),
                        sizeBytes: nil,
                        parameterSize: nil
                    )
                )
            }
        }

        var seen = Set<String>()
        var filtered: [RemoteLLMModelInfo] = []
        for model in rawModels {
            guard !model.name.isEmpty else { continue }
            guard !model.name.lowercased().contains("embed") else { continue }
            if seen.insert(model.name).inserted {
                filtered.append(model)
            }
        }
        return filtered
    }

    static func fetchModels(
        baseURL: String,
        apiKey: String = "",
        timeout: TimeInterval = 4
    ) async throws -> [RemoteLLMModelInfo] {
        let normalized = normalizedBaseURL(baseURL)
        guard !normalized.isEmpty else {
            throw ComicTranslationError.translationFailed("Invalid remote server URL.")
        }

        let style = apiStyle(for: normalized)
        let candidateEndpoints: [String]
        switch style {
            case .ollama:
                candidateEndpoints = ["\(normalized)/api/tags", "\(normalized)/v1/models"]
            case .openAICompatible:
                let suffix = "/chat/completions"
                let baseV1 = normalized.lowercased().hasSuffix(suffix)
                    ? String(normalized.dropLast(suffix.count))
                    : normalized
                candidateEndpoints = ["\(baseV1)/models"]
        }

        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)

        for (index, endpoint) in candidateEndpoints.enumerated() {
            guard let url = URL(string: endpoint), let host = url.host, !host.isEmpty else {
                throw ComicTranslationError.translationFailed("Invalid remote server URL: \(baseURL)")
            }

            var request = URLRequest(url: url, timeoutInterval: timeout)
            request.httpMethod = "GET"
            if !trimmedKey.isEmpty {
                request.setValue("Bearer \(trimmedKey)", forHTTPHeaderField: "Authorization")
            }

            let (data, response) = try await performDataRequest(
                request,
                endpointLabel: endpointLabel(for: baseURL)
            )
            if response.statusCode == 404 && index + 1 < candidateEndpoints.count {
                continue
            }
            guard (200..<300).contains(response.statusCode) else {
                let message = parseErrorMessage(from: data) ?? "Remote server error (HTTP \(response.statusCode))."
                throw ComicTranslationError.translationFailed(message)
            }
            return parseModelsResponse(from: data)
        }

        return []
    }

    static func sendChat(
        baseURL: String,
        model: String,
        apiKey: String = "",
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int = 768,
        temperature: Double = 0.1,
        timeout: TimeInterval = 60
    ) async throws -> String {
        let style = apiStyle(for: baseURL)
        let request = try buildChatRequest(
            baseURL: baseURL,
            model: model,
            apiKey: apiKey,
            systemPrompt: systemPrompt,
            userPrompt: userPrompt,
            maxTokens: maxTokens,
            temperature: temperature,
            timeout: timeout
        )

        let (data, response) = try await performDataRequest(
            request,
            endpointLabel: endpointLabel(for: baseURL)
        )
        guard (200..<300).contains(response.statusCode) else {
            let message = parseErrorMessage(from: data) ?? "Remote server error (HTTP \(response.statusCode))."
            throw ComicTranslationError.translationFailed(message)
        }
        return try extractChatContent(from: data, style: style)
    }

    private static func performDataRequest(
        _ request: URLRequest,
        endpointLabel: String
    ) async throws -> (Data, HTTPURLResponse) {
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let httpResponse = response as? HTTPURLResponse else {
                throw ComicTranslationError.translationFailed("Unexpected response from \(endpointLabel).")
            }
            return (data, httpResponse)
        } catch is CancellationError {
            throw CancellationError()
        } catch let urlError as URLError {
            if urlError.code == .cancelled {
                throw CancellationError()
            }
            throw ComicTranslationError.translationFailed(
                "Cannot reach server at \(endpointLabel). Check that your Mac is awake on Wi-Fi and Ollama is running."
            )
        } catch let error as ComicTranslationError {
            throw error
        } catch {
            throw ComicTranslationError.translationFailed(error.localizedDescription)
        }
    }

    private static func ollamaContent(from json: [String: Any]) -> String? {
        guard
            let message = json["message"] as? [String: Any],
            let content = message["content"] as? String
        else {
            return nil
        }
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func openAIContent(from json: [String: Any]) -> String? {
        guard
            let choices = json["choices"] as? [[String: Any]],
            let first = choices.first,
            let message = first["message"] as? [String: Any],
            let content = message["content"] as? String
        else {
            return nil
        }
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func parseErrorMessage(from data: Data) -> String? {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return parseErrorMessage(from: json)
    }

    private static func parseErrorMessage(from json: [String: Any]) -> String? {
        if let errorString = json["error"] as? String, !errorString.isEmpty {
            return errorString
        }
        if let errorObj = json["error"] as? [String: Any],
           let message = errorObj["message"] as? String,
           !message.isEmpty
        {
            return message
        }
        return nil
    }
}

/// Manages reachability state and live model discovery for the configured remote inference server.
@MainActor
final class RemoteLLMServerManager: ObservableObject {
    typealias ModelsFetcher = @Sendable (String, String, TimeInterval) async throws -> [RemoteLLMModelInfo]

    static let shared = RemoteLLMServerManager()

    @Published private(set) var availableModels: [RemoteLLMModelInfo] = []
    @Published private(set) var isRefreshing = false
    @Published private(set) var isReachable: Bool?
    @Published private(set) var lastError: String?

    private let modelsFetcher: ModelsFetcher
    private var refreshGeneration: UInt64 = 0
    private var activeRefreshCount = 0

    init(
        modelsFetcher: @escaping ModelsFetcher = { baseURL, apiKey, timeout in
            try await RemoteLLMClient.fetchModels(baseURL: baseURL, apiKey: apiKey, timeout: timeout)
        }
    ) {
        self.modelsFetcher = modelsFetcher
    }

    @discardableResult
    func refreshModels(
        serverURL: String? = nil,
        apiKey: String? = nil,
        timeout: TimeInterval = 4
    ) async -> [RemoteLLMModelInfo] {
        let resolvedURL = serverURL ?? AppSettings.translation.remoteURL.get()
        let resolvedKey = apiKey ?? AppSettings.translation.remoteAPIKey.get()

        refreshGeneration &+= 1
        let generation = refreshGeneration
        activeRefreshCount += 1
        isRefreshing = true
        defer {
            activeRefreshCount = max(0, activeRefreshCount - 1)
            isRefreshing = activeRefreshCount > 0
        }

        do {
            let models = try await modelsFetcher(resolvedURL, resolvedKey, timeout)
            guard generation == refreshGeneration else {
                return availableModels
            }
            availableModels = models
            isReachable = true
            lastError = nil
            return models
        } catch is CancellationError {
            return availableModels
        } catch {
            guard generation == refreshGeneration else {
                return availableModels
            }
            isReachable = false
            lastError = error.localizedDescription
            availableModels = []
            return []
        }
    }
}
