# SPDX-FileCopyrightText: 2026 Hyperbond Studio Pte. Ltd.
# SPDX-License-Identifier: GPL-2.0-or-later
"""Remote OpenAI-compatible personal servers (ai_providers.rst, "Personal model servers").

A personal endpoint the person marks ``remote`` (an ``https://`` address outside their own network): any host,
Responses only, their own key or none, no team. Covers the parse (``custom_endpoints``), the stored entry and its
route (``personal_endpoints``, ``credential_binding``), the name lookup without the own-network fence
(``endpoint_pin``), the coding spec and launch pinning (``endpoint_connections``, ``team_runtime``), model
discovery against a fake remote server (``endpoint_discovery``) and adding one end to end
(``personal_endpoint_ui``) with a stand-in ui and no key store. No real server or DNS name is contacted; the
remote name is a documentation name and every lookup is a stand-in.
"""

import suite_isolation  # noqa: F401  First: this test never sees a real provider login (provider_isolation.py).

import json
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/addons_core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from angelo_agent import (credential_binding, custom_endpoints, endpoint_connections, endpoint_discovery,  # noqa: E402
                          endpoint_pin, personal_endpoint_ui, personal_endpoints, team_runtime)
from angelo_agent.endpoint_connections import mode_for  # noqa: E402
from angelo_agent.provider_registry import custom_provider, is_coding_mode, organization_mode  # noqa: E402

ID = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
REMOTE_URL = "https://llm.example.com"
KEY = "remote-test-key-0123456789"


def entry(**changes):
    value = {"id": ID, "name": "Workshop LLM", "baseUrl": REMOTE_URL, "remote": True,
             "formats": {"openai-responses": {"path": "/v1"}}, "credential": "member_key",
             "models": [{"id": "vendor/model-1", "format": "openai-responses"}]}
    value.update(changes)
    return value


def parsed(**changes):
    return custom_endpoints.endpoint(entry(**changes), source="personal")


def lookup(*addresses):
    def resolve(host, port, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in addresses]
    return resolve


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, limit=-1):
        return json.dumps({"data": [{"id": "vendor/model-1"}, {"id": "vendor/model-2"}]}).encode()


class RecordingOpener:
    def __init__(self):
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        return FakeResponse()


class RemoteParseTests(unittest.TestCase):
    def test_a_remote_https_responses_server_parses(self):
        endpoint = parsed()
        self.assertIsNotNone(endpoint)
        self.assertTrue(endpoint.personal)
        self.assertTrue(endpoint.remote)
        self.assertEqual(endpoint.url("openai-responses"), REMOTE_URL + "/v1")
        self.assertEqual(endpoint.host, "llm.example.com")

    def test_remote_needs_https_and_responses_only(self):
        self.assertIsNone(parsed(baseUrl="http://llm.example.com"))            # Clear http to the internet.
        self.assertIsNone(parsed(baseUrl="http://203.0.113.9:8000"))           # A public address in clear.
        self.assertIsNone(parsed(formats={"anthropic-messages": {"path": ""}},
                                   models=[{"id": "m", "format": "anthropic-messages"}]))
        self.assertIsNone(parsed(remote="yes"))                                # Marked in so many words only.
        self.assertIsNone(custom_endpoints.endpoint(entry()))                  # Only a person's own entry.

    def test_unmarked_entries_keep_the_own_network_rule(self):
        self.assertIsNone(parsed(remote=False))   # The same public host, unmarked: refused.
        plain = entry()
        del plain["remote"]
        self.assertIsNone(custom_endpoints.endpoint(plain, source="personal"))
        local = dict(plain, baseUrl="http://localhost:1234", credential="none")
        found = custom_endpoints.endpoint(local, source="personal")
        self.assertIsNotNone(found)
        self.assertFalse(found.remote)


class DescribeAndRouteTests(unittest.TestCase):
    def test_describe_marks_a_remote_address(self):
        value = personal_endpoints.describe("LLM", REMOTE_URL + "/v1/", "openai-responses", ["vendor/model-1"], True)
        self.assertIsNotNone(value)
        self.assertEqual(value["baseUrl"], REMOTE_URL)
        self.assertIs(value["remote"], True)
        endpoint = custom_endpoints.endpoint(value, source="personal")
        self.assertTrue(endpoint.remote)

    def test_describe_refuses_remote_anthropic_and_clear_http(self):
        self.assertIsNone(personal_endpoints.describe("", REMOTE_URL, "anthropic-messages", ["m"], False))
        self.assertIsNone(personal_endpoints.describe("", "http://llm.example.com", "openai-responses", ["m"], False))

    def test_the_route_says_which_kind_the_address_was_taken_for(self):
        remote = credential_binding.personal_discovery_route(REMOTE_URL + "/v1")
        self.assertEqual((remote["destination"], remote["remote"]), (REMOTE_URL, True))
        local = credential_binding.personal_discovery_route("http://localhost:11434")
        self.assertEqual((local["destination"], local["remote"]), ("http://localhost:11434", False))
        own_https = credential_binding.personal_discovery_route("https://192.168.1.20:8443/v1")
        self.assertFalse(own_https["remote"])   # The person's own network is preferred over remote.
        self.assertIsNone(credential_binding.personal_discovery_route("http://llm.example.com"))
        self.assertIsNone(credential_binding.personal_discovery_route(REMOTE_URL, remote=False))
        self.assertIsNotNone(credential_binding.personal_discovery_route(REMOTE_URL, remote=True))

    def test_a_remote_endpoint_round_trips_through_the_file(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(folder, ignore_errors=True))
        value = personal_endpoints.describe("LLM", REMOTE_URL, "openai-responses", ["vendor/model-1"], True)
        personal_endpoints.add(folder, value)
        endpoints, left_out, _state = personal_endpoints.load(folder)
        self.assertEqual(left_out, 0)
        self.assertEqual([(e.name, e.remote) for e in endpoints], [("LLM", True)])
        stored = json.loads(personal_endpoints.path_in(folder).read_text())["endpoints"]
        self.assertIs(stored[0]["remote"], True)
        route = credential_binding.endpoint_route(endpoints[0])
        self.assertEqual(route["formats"]["openai-responses"][0], REMOTE_URL + "/v1")


class PinTests(unittest.TestCase):
    def test_a_remote_name_resolves_without_the_own_network_fence(self):
        self.assertEqual(endpoint_pin.addresses("llm.example.com", 443, lookup("203.0.113.9"), own_only=False),
                         ["203.0.113.9"])
        with self.assertRaises(endpoint_pin.Refused):
            endpoint_pin.addresses("llm.example.com", 443, lookup("203.0.113.9"))
        self.assertEqual(endpoint_pin.addresses("203.0.113.9", 443, lookup(), own_only=False), ["203.0.113.9"])
        with self.assertRaises(endpoint_pin.Refused):
            endpoint_pin.addresses("203.0.113.9", 443, lookup())

    def test_a_remote_https_launch_keeps_the_name(self):
        url, hosts = endpoint_pin.launch(REMOTE_URL + "/v1", lookup("203.0.113.9"), own_only=False)
        self.assertEqual((url, hosts), (REMOTE_URL + "/v1", ["llm.example.com"]))


class SpecAndLaunchTests(unittest.TestCase):
    def test_the_remote_spec_is_a_personal_coding_connection(self):
        endpoint = parsed()
        endpoint_connections.set_personal([endpoint], True)
        self.addCleanup(lambda: endpoint_connections.set_personal(()))
        mode = mode_for(endpoint.id, "openai-responses", personal=True)
        spec = endpoint_connections.spec(mode)
        self.assertTrue(spec["personal_endpoint"])
        self.assertTrue(spec["remote"])
        self.assertEqual(spec["base_url"], REMOTE_URL + "/v1")
        self.assertEqual(spec["wire_api"], "responses")
        self.assertTrue(is_coding_mode(mode))
        self.assertFalse(organization_mode(mode))   # Personal: no team, no seat, the policy decides.
        self.assertTrue(custom_provider(mode))
        records = list(endpoint_connections.personal_records([endpoint]).values())
        self.assertEqual([r["mode"] for r in records], [mode])
        self.assertTrue(records[0]["personal_endpoint"])

    def test_the_launch_pins_the_remote_name_checked(self):
        endpoint = parsed()
        endpoint_connections.set_personal([endpoint], True)
        self.addCleanup(lambda: endpoint_connections.set_personal(()))
        mode = mode_for(endpoint.id, "openai-responses", personal=True)
        spec = endpoint_connections.spec(mode)
        with patch.object(endpoint_pin, "_resolve", lookup("203.0.113.9")):
            pinned = team_runtime._pinned(mode, spec)
        self.assertEqual(pinned["base_url"], REMOTE_URL + "/v1")
        self.assertEqual(pinned["host"], "llm.example.com")


class DiscoveryAndAddTests(unittest.TestCase):
    def test_find_models_against_a_fake_remote_server(self):
        opener = RecordingOpener()
        state, found = endpoint_discovery.models(REMOTE_URL, KEY, opener=opener, remote=True)
        self.assertEqual((state, found), ("done", ["vendor/model-1", "vendor/model-2"]))
        request = opener.requests[0]
        self.assertEqual(request.full_url, REMOTE_URL + "/v1/models")
        self.assertEqual(request.headers.get("Authorization"), "Bearer " + KEY)

    def test_add_a_remote_server_end_to_end(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(folder, ignore_errors=True))
        fake_ui = SimpleNamespace(
            connection_directory=lambda: folder, _memory_keys={}, connection_in_use=lambda _id: False,
            replace_connection_key=lambda rec, key: fake_ui._memory_keys.__setitem__(rec["id"], key))
        with patch.object(personal_endpoint_ui, "_ui", lambda: fake_ui), \
                patch.object(personal_endpoint_ui, "_vault", lambda: None), \
                patch.object(personal_endpoint_ui, "_policy_allows", lambda: True), \
                patch.object(personal_endpoint_ui, "start_check", lambda *a, **k: True):
            endpoint_id = personal_endpoint_ui.add("LLM", REMOTE_URL + "/v1", "openai-responses",
                                                   ["vendor/model-1"], KEY)
            endpoint = endpoint_connections.find_personal(endpoint_id)
            self.assertIsNotNone(endpoint)
            self.assertTrue(endpoint.remote)
            self.assertTrue(personal_endpoint_ui.has_key(endpoint_id))
        personal_endpoint_ui.close()


if __name__ == "__main__":
    unittest.main()
