import Testing
@testable import FreefallCore

@Suite struct BrainLaunchTests {
    static let fake = "sk-or-v1-" + String(repeating: "x", count: 16)  // synthetic, built at runtime
    @Test func providerSpecUsesModelOrDefault() {
        #expect(BrainLaunch.providers.map(\.name) == ["Local", "Demo"])
        #expect(BrainLaunch.keyAccounts.isEmpty)
        #expect(BrainLaunch.spec(provider: "Local", model: "") == "ollama:Qwen4-35B-A3B-FITQ-4.00bpw")
        #expect(BrainLaunch.spec(provider: "Local", model: "llava") == "ollama:llava")
        #expect(BrainLaunch.spec(provider: "Demo", model: "") == "fake:demo")
        // Legacy cloud provider names fall back cleanly to Local.
        #expect(BrainLaunch.provider(named: "OpenAI").name == "Local")
        #expect(BrainLaunch.provider(named: "ChatGPT plan").name == "Local")
        #expect(BrainLaunch.provider(named: "Demo").keyAccount == nil)
    }

    @Test func migrateSelectionResetsCustomCloudModelsButKeepsLocalModels() {
        let a = BrainLaunch.migrateSelection(provider: "OpenAI", model: "gpt-4o")
        #expect(a.provider == "Local" && a.model == "Qwen4-35B-A3B-FITQ-4.00bpw")
        let b = BrainLaunch.migrateSelection(provider: "OpenRouter", model: "anthropic/claude-sonnet-4")
        #expect(b.provider == "Local" && b.model == "Qwen4-35B-A3B-FITQ-4.00bpw")
        let c = BrainLaunch.migrateSelection(provider: "Local", model: "my-custom-vlm:latest")
        #expect(c.provider == "Local" && c.model == "my-custom-vlm:latest")
        let d = BrainLaunch.migrateSelection(provider: "Demo", model: "")
        #expect(d.provider == "Demo" && d.model == "demo")
    }

    @Test func brainGetsNoCloudKeysInLocalFirstMode() {
        #expect(BrainLaunch.brainKeyAccounts(provider: "Local", liveProvider: "gemini-live:gemini-4-live").isEmpty)
        #expect(BrainLaunch.brainKeyAccounts(provider: "Demo", liveProvider: "openai-realtime:gpt-realtime").isEmpty)
    }

    @Test func childEnvironmentCarriesLocalServerURLAndKeys() {
        let env = BrainLaunch.childEnvironment(base: ["PATH": "/usr/bin", "OPENAI_API_KEY": "inherited"],
                                               keys: ["OPENROUTER_API_KEY": Self.fake, "OPENAI_API_KEY": ""],
                                               localServerURL: "http://127.0.0.1:8000/v1")
        #expect(env["OPENROUTER_API_KEY"] == Self.fake)
        #expect(env["OPENAI_API_KEY"] == "inherited")  // an empty Keychain value never blanks the environment
        #expect(env["FREEFALL_APP_KEYS"] == "OPENROUTER_API_KEY")
        #expect(env["FREEFALL_OLLAMA_BASE_URL"] == "http://127.0.0.1:8000/v1")
        #expect(env["FREEFALL_EXIT_WITH_APP"] == "1" && env["PYTHONUNBUFFERED"] == "1" && env["PATH"] == "/usr/bin")
        #expect(BrainLaunch.childEnvironment(base: [:], keys: [:])["FREEFALL_APP_KEYS"] == "")
        #expect(BrainLaunch.childEnvironment(base: [:], keys: [:], localServerURL: "   ")["FREEFALL_OLLAMA_BASE_URL"] == nil)
    }

    @Test func keyFingerprintChangesWithTheKey() {
        let a = BrainLaunch.fingerprint(["OPENROUTER_API_KEY": "one"])
        #expect(a == BrainLaunch.fingerprint(["OPENROUTER_API_KEY": "one", "OPENAI_API_KEY": ""]))
        #expect(a != BrainLaunch.fingerprint(["OPENROUTER_API_KEY": "two"]))
        #expect(a != BrainLaunch.fingerprint([:]))
    }

    @Test func externalBrainNoteUsesPlainLocalText() {
        let n = BrainLaunch.externalBrainNote(brainURL: "ws://127.0.0.1:8765/v1/session", provider: "Local", keySaved: false)
        #expect(n.contains("already running"))
        #expect(!n.contains("key"))
        #expect(!BrainLaunch.externalBrainNote(brainURL: "u", provider: "Demo", keySaved: true).contains("key"))
    }

    @Test func redactScrubsKeysAndTokenShapes() {
        let key = "plain-synthetic-value-42"
        let t = BrainLaunch.redact("bad \(key) Bearer abcdef123456 sk-or-v1-abcdef123 ?key=AIzaXYZ&alt=sse", secrets: [key, "short"])
        #expect(!t.contains(key) && !t.contains("abcdef123456") && !t.contains("sk-or") && !t.contains("AIzaXYZ"))
        #expect(t.contains("Bearer [redacted]") && t.contains("alt=sse") && t.hasPrefix("bad "))
    }

    @Test func demoModelAlwaysGetsADryRun() {
        // Demo picked with Drive allowed: the scripted click and typing must stay a dry run
        // (or Guide, which never acts and refuses those lines in the executor).
        for requested in InputMode.allCases {
            for consent in [false, true] {
                #expect(BrainLaunch.effectiveMode(requested: requested, provider: "Demo", driveConsent: consent)
                        == (requested == .guide ? .guide : .dryRun))
            }
        }
        #expect(BrainLaunch.provider(named: "Demo").scripted)
        #expect(BrainLaunch.providers.filter(\.scripted).map(\.name) == ["Demo"])
        // Real models keep the requested mode; Drive still needs consent.
        #expect(BrainLaunch.effectiveMode(requested: .drive, provider: "OpenAI", driveConsent: true) == .drive)
        #expect(BrainLaunch.effectiveMode(requested: .drive, provider: "OpenAI", driveConsent: false) == .background)
        #expect(BrainLaunch.effectiveMode(requested: .background, provider: "Local", driveConsent: false) == .background)
        #expect(BrainLaunch.effectiveMode(requested: .dryRun, provider: "Gemini", driveConsent: true) == .dryRun)
    }

    @Test func onlyLocalURLsAreStarted() {
        let a = BrainLaunch.localEndpoint("ws://127.0.0.1:8765/v1/session")
        #expect(a?.host == "127.0.0.1" && a?.port == 8765)
        let b = BrainLaunch.localEndpoint("ws://localhost:9000/v1/session")
        #expect(b?.host == "127.0.0.1" && b?.port == 9000)
        #expect(BrainLaunch.localEndpoint("ws://localhost/v1/session")!.port == 8765)
        #expect(BrainLaunch.localEndpoint("wss://brain.example.com/v1/session") == nil)
        #expect(BrainLaunch.localEndpoint("not a url") == nil)
    }

    let app = "/src/freefall/app/build/Freefall.app"

    func command(_ install: BrainLaunch.Install?, files: Set<String>) throws -> BrainLaunch.Command {
        try BrainLaunch.command(install: install, bundlePath: app, uvCandidates: ["/u/.local/bin/uv", "/opt/homebrew/bin/uv"],
                                host: "127.0.0.1", port: 8765, providerSpec: "fake:demo", exists: { files.contains($0) })
    }

    @Test func prefersRecordedVenvThenVenvNextToTheApp() throws {
        #expect(BrainLaunch.rootNextTo(bundlePath: app) == "/src/freefall")
        let recorded = try command(.init(python: "/x/.venv/bin/python", root: "/x"), files: ["/x/.venv/bin/python", "/x/pyproject.toml"])
        #expect(recorded.executable == "/x/.venv/bin/python")
        #expect(recorded.arguments == ["-m", "freefall.cli", "serve", "--host", "127.0.0.1", "--port", "8765", "--provider", "fake:demo"])
        let near = try command(nil, files: ["/src/freefall/pyproject.toml", "/src/freefall/.venv/bin/python"])
        #expect(near.executable == "/src/freefall/.venv/bin/python")
    }

    @Test func fallsBackToUvThenExplains() throws {
        let uv = try command(nil, files: ["/src/freefall/pyproject.toml", "/opt/homebrew/bin/uv"])
        #expect(uv.executable == "/opt/homebrew/bin/uv")
        #expect(Array(uv.arguments.prefix(5)) == ["run", "--quiet", "--project", "/src/freefall", "python"])
        #expect(throws: BrainLaunch.LaunchError.notInstalled) { try command(nil, files: ["/opt/homebrew/bin/uv"]) }
        #expect(throws: BrainLaunch.LaunchError.notInstalled) { try command(.init(python: "/gone/python"), files: []) }
    }

    @Test func explainsCommonFailuresInPlainWords() {
        #expect(BrainLaunch.explain(logTail: "ModuleNotFoundError: No module named 'websockets'", port: 8765).contains("make app"))
        #expect(BrainLaunch.explain(logTail: "error: port 8765 is already in use.", port: 8765).hasPrefix("Port 8765 is taken"))
        #expect(BrainLaunch.explain(logTail: "PermissionError: ~/.freefall must be private (0700)", port: 1).contains("chmod 700"))
        #expect(BrainLaunch.explain(logTail: "boom\nValueError: bad provider\n\n", port: 1) == "The brain stopped: ValueError: bad provider")
        #expect(BrainLaunch.explain(logTail: "", port: 1).contains("brain.log"))
    }
}
