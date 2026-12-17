import XCTest
@testable import FreefallClient

final class KokoroSpeechTests: XCTestCase {
    func testKokoroEngineUsesLocalEndpointAndOmitsAuthHeader() {
        let settings = SpeechSettings(enabled: true, engine: .kokoro, voice: "af_bella", rate: 0.5)
        let engine = Speech.make(settings, openAIKey: { nil })
        guard let speech = engine as? OpenAISpeech else {
            return XCTFail("Expected OpenAISpeech instance for .kokoro")
        }
        XCTAssertEqual(speech.name, "kokoro")
        let req = speech.request(for: "Hello local voice")
        XCTAssertEqual(req.url, Speech.localKokoroEndpoint)
        XCTAssertNil(req.value(forHTTPHeaderField: "Authorization"))
        XCTAssertEqual(req.value(forHTTPHeaderField: "Content-Type"), "application/json")
    }

    func testKokoroInvalidVoiceFallsBackToDefaultHeart() throws {
        let settings = SpeechSettings(enabled: true, engine: .kokoro, voice: "alloy", rate: 0.5)
        guard let speech = Speech.make(settings, openAIKey: { nil }) as? OpenAISpeech else {
            return XCTFail("Expected OpenAISpeech instance for .kokoro")
        }
        let body = try XCTUnwrap(speech.request(for: "Test").httpBody)
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: body) as? [String: Any])
        XCTAssertEqual(json["voice"] as? String, "af_heart")
        XCTAssertEqual(json["model"] as? String, "kokoro-82m")
    }

    func testKokoroEndpointDerivesPortPlusSevenFromBrainURL() {
        XCTAssertEqual(Speech.localKokoroEndpoint.absoluteString, "http://127.0.0.1:8772/v1/audio/speech")
        XCTAssertEqual(
            Speech.kokoroEndpoint(for: "ws://127.0.0.1:8765/v1/session").absoluteString,
            "http://127.0.0.1:8772/v1/audio/speech"
        )
        XCTAssertEqual(
            Speech.kokoroEndpoint(for: "ws://localhost:9000/v1/session").absoluteString,
            "http://127.0.0.1:9007/v1/audio/speech"
        )
        XCTAssertEqual(
            Speech.kokoroEndpoint(for: "ws://[::1]:8800/v1/session").absoluteString,
            "http://127.0.0.1:8807/v1/audio/speech"
        )
        XCTAssertEqual(
            Speech.kokoroEndpoint(for: "ws://127.0.0.1:8783/v1/session"),
            Speech.localKokoroEndpoint
        )
        XCTAssertEqual(
            Speech.kokoroEndpoint(for: "wss://remote.example:8765/v1/session"),
            Speech.localKokoroEndpoint
        )
        XCTAssertEqual(Speech.kokoroEndpoint(for: nil), Speech.localKokoroEndpoint)

        let settings = SpeechSettings(enabled: true, engine: .kokoro, voice: "af_heart", rate: 0.5)
        let speech = Speech.make(settings, openAIKey: { nil }, brainURL: "ws://127.0.0.1:9000/v1/session") as? OpenAISpeech
        XCTAssertEqual(speech?.request(for: "Hi").url?.absoluteString, "http://127.0.0.1:9007/v1/audio/speech")
    }
}
